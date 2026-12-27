// Attention for many sequences in one GPU job.
//
// One threadgroup computes the result for one row and one head. It has 32 SIMD groups with 32
// lanes each:
//
//   - The SIMD groups share the tokens. Group 0 reads tokens 0, 32, 64 ... and group 1 reads
//     tokens 1, 33, 65 ...
//   - The lanes share the numbers of each key and value. With 128 numbers per head every lane
//     handles 4 of them.
//
// This file is only the body of the function. MLX adds the arguments.

constexpr int LANES = 32;
constexpr int PART = HEAD_DIM / LANES;

const uint group = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint head = threadgroup_position_in_grid.x;
const uint row = threadgroup_position_in_grid.y;

threadgroup float group_best[LANES];
threadgroup float group_total[LANES];
threadgroup float group_result[LANES * LANES];

const device T* query = queries + (row * NUM_HEADS + head) * HEAD_DIM + lane * PART;
const size_t head_start = size_t(head / HEADS_PER_KV) * NUM_SLOTS * HEAD_DIM + lane * PART;
const device T* head_keys = keys + head_start;
const device T* head_values = values + head_start;

const float scale = rsqrt(float(HEAD_DIM));
float q[PART];
float result[PART];
for (int i = 0; i < PART; i++) {
  q[i] = scale * float(query[i]);
  result[i] = 0;
}

// Softmax needs the best score of all tokens. We only know the best one so far. So we shrink
// everything we have whenever a better one shows up.
float best = -metal::numeric_limits<float>::max();
float total = 0;
for (uint token = group; token < num_tokens[row]; token += LANES) {
  const size_t slot = size_t(blocks[first_block[row] + token / BLOCK_SIZE]) * BLOCK_SIZE + token % BLOCK_SIZE;
  const device T* key = head_keys + slot * HEAD_DIM;
  const device T* value = head_values + slot * HEAD_DIM;

  float score = 0;
  for (int i = 0; i < PART; i++) {
    score += q[i] * float(key[i]);
  }
  score = simd_sum(score);

  const float new_best = max(best, score);
  const float shrink = fast::exp(best - new_best);
  const float weight = fast::exp(score - new_best);
  best = new_best;
  total = total * shrink + weight;
  for (int i = 0; i < PART; i++) {
    result[i] = result[i] * shrink + weight * float(value[i]);
  }
}

// Every group has the result for its own tokens. Now add them up.
if (lane == 0) {
  group_best[group] = best;
  group_total[group] = total;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const float overall_best = simd_max(group_best[lane]);
const float shrink = fast::exp(group_best[lane] - overall_best);
const float overall_total = simd_sum(group_total[lane] * shrink);

// Here the roles swap. Group n finishes the part that lane n worked on in all groups.
device T* output = out + (row * NUM_HEADS + head) * HEAD_DIM + group * PART;
for (int i = 0; i < PART; i++) {
  group_result[lane * LANES + group] = result[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  output[i] = T(simd_sum(group_result[group * LANES + lane] * shrink) / overall_total);
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
