#ifndef TEMPLATES_H
#define TEMPLATES_H

#include <avr/pgmspace.h>
#include <stdint.h>

#define NUM_WORDS 4
#define NUM_WINDOWS 10
#define NUM_FEATURES 3

const char word_labels[NUM_WORDS][8] = {"ON", "START", "LEFT", "RIGHT"};

const uint8_t frame_weights[NUM_WINDOWS] PROGMEM = {5, 8, 10, 12, 15, 15, 12, 10, 8, 5};

const uint8_t word_templates[NUM_WORDS][NUM_WINDOWS][NUM_FEATURES] PROGMEM = {
    // [0] ON
    {
        {8, 108, 3},
        {13, 116, 6},
        {34, 116, 18},
        {40, 126, 21},
        {109, 172, 100},
        {193, 222, 182},
        {114, 187, 98},
        {77, 150, 48},
        {55, 121, 16},
        {33, 88, 5}
    },
    // [1] START
    {
        {2, 157, 8},
        {2, 143, 10},
        {1, 158, 6},
        {13, 196, 24},
        {72, 125, 78},
        {157, 128, 158},
        {176, 108, 170},
        {113, 101, 103},
        {21, 99, 18},
        {4, 81, 2}
    },
    // [2] LEFT
    {
        {3, 116, 1},
        {5, 146, 1},
        {9, 135, 4},
        {49, 152, 42},
        {113, 163, 112},
        {106, 164, 92},
        {110, 198, 96},
        {56, 214, 56},
        {22, 212, 21},
        {4, 187, 3}
    },
    // [3] RIGHT
    {
        {3, 143, 1},
        {3, 175, 2},
        {32, 158, 23},
        {115, 186, 118},
        {184, 205, 173},
        {141, 194, 130},
        {67, 188, 60},
        {34, 175, 31},
        {11, 180, 9},
        {3, 174, 3}
    }
};

#endif // TEMPLATES_H
