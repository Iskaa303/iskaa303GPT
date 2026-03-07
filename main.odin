package main

import "core:time"
import "core:slice"
import "core:log"
import "core:os"
import "core:math/rand"

FILE_PATH :: "data/tinyshakespeare.txt"

BATCH_SIZE :: 4
BLOCK_SIZE :: 8

get_vocabulary :: proc(s: string) -> []rune {
    seen := make(map[rune]bool)
    result: [dynamic]rune

    for r in s {
        if !seen[r] {
            seen[r] = true
            append(&result, r)
        }
    }

    slice.sort(result[:])

    return result[:]
}

encode :: proc(s: string) -> []int {
    result: [dynamic]int
    for r in s {
        append(&result, int(r))
    }
    return result[:]
}

decode :: proc(l: []int) -> string {
    result: [dynamic]u8
    for i in l {
        append(&result, u8(i))
    }
    return string(result[:])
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
}