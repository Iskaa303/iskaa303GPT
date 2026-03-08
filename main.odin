package main

import "core:math"
import "core:mem"
import "core:time"
import "core:slice"
import "core:log"
import "core:os"
import "core:math/rand"

FILE_PATH :: "data/tinyshakespeare.txt"

BATCH_SIZE :: 32
BLOCK_SIZE :: 8

MAX_ITERS :: 3000
EVAL_INTERVAL :: 300
LEARNING_RATE :: 1e-2
EVAL_ITERS :: 200

stoi: map[rune]int
itos: map[int]rune

get_vocabulary :: proc(s: string) -> []rune {
    seen := make(map[rune]bool)
    defer delete(seen)
    result: [dynamic]rune

    for r in s {
        if !seen[r] {
            seen[r] = true
            append(&result, r)
        }
    }

    slice.sort(result[:])

    for r, i in result {
        stoi[r] = i
        itos[i] = r
    }

    return result[:]
}

encode :: proc(s: string) -> []int {
    result := make([]int, len(s))
    i := 0
    for r in s {
        result[i] = stoi[r]
        i += 1
    }
    return result[:]
}

decode :: proc(l: []int) -> string {
    result := make([]u8, len(l))
    for i, idx in l {
        result[idx] = u8(itos[i])
    }
    return string(result)
}

get_batch :: proc(data: []int) -> ([][]int, [][]int) {
    x_batch := make([][]int, BATCH_SIZE)
    y_batch := make([][]int, BATCH_SIZE)

    for i in 0..< BATCH_SIZE {
        start := rand.int_range(0, len(data) - BLOCK_SIZE)
        x_batch[i] = data[start : start + BLOCK_SIZE]
        y_batch[i] = data[start + 1 : start + BLOCK_SIZE + 1]
    }

    return x_batch, y_batch
}

BigramLanguageModel :: struct {
    vocab_size: int,
    embedding_table: []f32,
    gradients: []f32,
    mean: []f32,
    variance: []f32,
}

init_bigram_language_model :: proc(vocab_size: int, allocator := context.allocator) -> BigramLanguageModel {
    model: BigramLanguageModel
    model.vocab_size = vocab_size

    model.embedding_table = make([]f32, vocab_size * vocab_size, allocator)

    model.gradients = make([]f32, vocab_size * vocab_size, allocator)
    model.mean = make([]f32, vocab_size * vocab_size, allocator)
    model.variance = make([]f32, vocab_size * vocab_size, allocator)

    for i in 0..< len(model.embedding_table) {
        model.embedding_table[i] = rand.float32_range(-0.01, 0.01)
    }

    return model
}

forward :: proc(
    model: BigramLanguageModel,
    idx: [][]int,
    targets: [][]int = nil,
    allocator := context.allocator
) -> (logits: []f32, loss: f32) {
    B := len(idx)           // Batch
    T := len(idx[0])        // Time
    C := model.vocab_size   // Channels

    logits = make([]f32, B * T * C, allocator)

    for b in 0..< B {
        for t in 0..< T {
            token_id := idx[b][t]
            
            table_row_start := token_id * C
            dest_offset := (b * T + t) * C

            mem.copy(&logits[dest_offset], &model.embedding_table[table_row_start], size_of(f32) * C)
        }
    }

    if targets != nil {
        total_loss: f32 = 0.0

        for i in 0..< (B * T) {
            b := i / T
            t := i % T

            row_offset := i * C
            row := logits[row_offset : row_offset + C]
            target_id := targets[b][t]

            max_logit := row[0]
            for val in row {
                max_logit = math.max(max_logit, val)
            }

            sum_exp: f32 = 0.0
            for val in row {
                sum_exp += math.exp(val - max_logit)
            }

            // Cross-entropy loss
            log_prob := row[target_id] - max_logit - math.ln(sum_exp)
            total_loss -= log_prob
        }

        loss = total_loss / f32(B * T)
    }

    return logits, loss
}

sample_multinomial :: proc(probs: []f32) -> int {
    r := rand.float32()
    cumulative: f32 = 0.0
    for p, i in probs {
        cumulative += p
        if r < cumulative {
            return i
        }
    }
    return len(probs) - 1
}

generate :: proc(
    model: BigramLanguageModel,
    idx: [][]int,
    max_new_tokens: int,
    allocator := context.allocator
) -> [][]int {
    B := len(idx)
    T := len(idx[0])

    result := make([][]int, B, allocator)
    for b in 0..< B {
        result[b] = make([]int, T + max_new_tokens, allocator)
        copy(result[b][:T], idx[b])
    }

    for i in 0..< max_new_tokens {
        current_t := T + i

        logits, _ := forward(model, result, allocator = context.temp_allocator)

        for b in 0..< B {
            last_step_offset := (b * current_t + (current_t - 1)) * model.vocab_size
            row := logits[last_step_offset : last_step_offset + model.vocab_size]

            probs := make([]f32, model.vocab_size, context.temp_allocator)

            max_l := row[0]
            for val in row {
                max_l = math.max(max_l, val)
            }
            sum_exp: f32 = 0.0
            for j in 0..< model.vocab_size {
                probs[j] = math.exp(row[j] - max_l)
                sum_exp += probs[j]
            }

            for j in 0..< model.vocab_size {
                probs[j] /= sum_exp
            }

            next_token := sample_multinomial(probs)

            result[b][current_t] = next_token
        }
    }

    return result
}

adamw_step :: proc(
    model: ^BigramLanguageModel,
    step: int,
    learning_rate: f32,
    beta1: f32 = 0.9,
    beta2: f32 = 0.999,
    epsilon: f32 = 1e-8,
    weight_decay: f32 = 0.01,
) {
    t := f32(step + 1)

    for i in 0..< len(model.embedding_table) {
        g := model.gradients[i]

        // Update biased first moment estimate
        model.mean[i] = beta1 * model.mean[i] + (1.0 - beta1) * g

        // Update biased second moment estimate
        model.variance[i] = beta2 * model.variance[i] + (1.0 - beta2) * (g * g)

        // Compute bias-corrected first moment estimate
        m_hat := model.mean[i] / (1.0 - math.pow(beta1, t))

        // Compute bias-corrected second moment estimate
        v_hat := model.variance[i] / (1.0 - math.pow(beta2, t))

        // Update parameters with weight decay
        model.embedding_table[i] -= 
            learning_rate * (m_hat / (math.sqrt(v_hat) + epsilon) + weight_decay * model.embedding_table[i])
    }
}

estimate_loss :: proc(model: ^BigramLanguageModel, data: []int) -> f32 {
    total_loss: f32 = 0.0

    for _ in 0..< EVAL_ITERS {
        x_batch, y_batch := get_batch(data)
        _, loss := forward(model^, x_batch, y_batch, context.temp_allocator)
        total_loss += loss
        free_all(context.temp_allocator)
    }

    return total_loss / f32(EVAL_ITERS)
}

main :: proc() {
    context.logger = log.create_console_logger()
    defer log.destroy_console_logger(context.logger)

    seed := u64(time.to_unix_nanoseconds(time.now()))
    rand.reset(seed)

    file_data, ok := os.read_entire_file(FILE_PATH)
    if !ok {
        log.error(context.logger, "Failed to read file:", FILE_PATH)
        return
    }
    defer delete(file_data)

    chars := get_vocabulary(string(file_data))
    defer delete(chars)

    // log.infof("Unique characters in the file: %v", len(chars))
    // log.infof("Characters: %v", chars)

    // log.infof("Encode: %v", encode("hii there"))
    // log.infof("Decode: %s", decode(encode("hii there")))

    data := encode(string(file_data))
    defer delete(data)

    // log.infof("Shape: [%v], Type: %T", len(data), data[0])
    // log.infof("First 1000 encoded values: %v", data[:1000])

    n := int(0.9 * f64(len(data)))
    train_data := data[:n]
    val_data := data[n:]

    x_batch, y_batch := get_batch(train_data)
    // log.infof("x_batch shape: [%v][%v]", len(x_batch), len(x_batch[0]))
    // log.infof("x_batch: %v", x_batch)
    // log.infof("targets (y_batch) shape: [%v][%v]", len(y_batch), len(y_batch[0]))
    // log.infof("targets (y_batch): %v", y_batch)

    // for batch in 0..< BATCH_SIZE {
    //     for time in 0..< BLOCK_SIZE {
    //         context_batch := x_batch[batch][:time + 1]
    //         target := y_batch[batch][time]
    //         log.infof("When input is %v, the target is %v", context_batch, target)
    //     }
    // }

    model := init_bigram_language_model(len(chars))
    // logits, loss := forward(model, x_batch, y_batch)
    // log.infof("Logits shape: [%v][%v][%v]", BATCH_SIZE, BLOCK_SIZE, model.vocab_size)
    // log.infof("Loss: %v", loss)

    // log.infof(decode(generate(model, idx = [][]int{{0}}, max_new_tokens = 100)[0]))

    // Training loop
    for iter in 0..= MAX_ITERS {
        if iter % EVAL_INTERVAL == 0 {
            // Evaluate loss on train and validation sets
            train_loss := estimate_loss(&model, train_data)
            val_loss := estimate_loss(&model, val_data)

            log.infof("Iter %v: Train Loss = %v, Val Loss = %v", iter, train_loss, val_loss)

            free_all(context.temp_allocator)
        }

        x_batch, y_batch = get_batch(train_data)

        logits, loss := forward(model, x_batch, y_batch, context.temp_allocator)

        slice.fill(model.gradients, 0.0)

        // Backward pass
        B, T, C := BATCH_SIZE, BLOCK_SIZE, model.vocab_size
        for i in 0..< (B * T) {
            b := i / T
            t := i % T

            input_id := x_batch[b][t]
            target_id := y_batch[b][t]

            row_offset := i * C
            row := logits[row_offset : row_offset + C]

            // Softmax
            max_l := row[0]
            for val in row {
                max_l = math.max(max_l, val)
            }
            sum_exp: f32 = 0.0
            for val in row {
                sum_exp += math.exp(val - max_l)
            }

            for j in 0..< C {
                prob := math.exp(row[j] - max_l) / sum_exp
                grad := prob

                if j == target_id {
                    grad -= 1.0
                }

                // Average gradient over the batch and time
                model.gradients[input_id * C + j] += grad / f32(B * T)
            }
        }

        adamw_step(&model, iter, LEARNING_RATE)

        free_all(context.temp_allocator)
    }

    log.infof(decode(generate(model, idx = [][]int{{0}}, max_new_tokens = 300)[0]))
}