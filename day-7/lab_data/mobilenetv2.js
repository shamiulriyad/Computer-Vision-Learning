window.LAB = window.LAB || {};
window.LAB['mobilenetv2'] = {
 "total": 3538984,
 "input": 224,
 "layers": [
  {
   "name": "Conv1_relu",
   "label": "first conv",
   "shape": [
    112,
    112,
    32
   ],
   "params": 992,
   "channels": [
    31,
    5,
    24,
    25,
    4,
    1
   ],
   "maps": "images/lab/mobilenetv2_Conv1_relu.jpg"
  },
  {
   "name": "expanded_conv_project_BN",
   "label": "block 0",
   "shape": [
    112,
    112,
    16
   ],
   "params": 992,
   "channels": [
    8,
    9,
    2,
    3,
    5,
    11
   ],
   "maps": "images/lab/mobilenetv2_expanded_conv_project_BN.jpg"
  },
  {
   "name": "block_1_project_BN",
   "label": "block 1",
   "shape": [
    56,
    56,
    24
   ],
   "params": 5568,
   "channels": [
    10,
    23,
    11,
    18,
    13,
    21
   ],
   "maps": "images/lab/mobilenetv2_block_1_project_BN.jpg"
  },
  {
   "name": "block_2_add",
   "label": "block 2",
   "shape": [
    56,
    56,
    24
   ],
   "params": 9456,
   "channels": [
    23,
    9,
    0,
    10,
    11,
    22
   ],
   "maps": "images/lab/mobilenetv2_block_2_add.jpg"
  },
  {
   "name": "block_3_project_BN",
   "label": "block 3",
   "shape": [
    28,
    28,
    32
   ],
   "params": 10640,
   "channels": [
    14,
    13,
    6,
    18,
    21,
    16
   ],
   "maps": "images/lab/mobilenetv2_block_3_project_BN.jpg"
  },
  {
   "name": "block_4_add",
   "label": "block 4",
   "shape": [
    28,
    28,
    32
   ],
   "params": 15680,
   "channels": [
    14,
    13,
    6,
    18,
    9,
    19
   ],
   "maps": "images/lab/mobilenetv2_block_4_add.jpg"
  },
  {
   "name": "block_5_add",
   "label": "block 5",
   "shape": [
    28,
    28,
    32
   ],
   "params": 15680,
   "channels": [
    14,
    13,
    6,
    28,
    18,
    21
   ],
   "maps": "images/lab/mobilenetv2_block_5_add.jpg"
  },
  {
   "name": "block_6_project_BN",
   "label": "block 6",
   "shape": [
    14,
    14,
    64
   ],
   "params": 21952,
   "channels": [
    16,
    62,
    54,
    5,
    59,
    47
   ],
   "maps": "images/lab/mobilenetv2_block_6_project_BN.jpg"
  },
  {
   "name": "block_7_add",
   "label": "block 7",
   "shape": [
    14,
    14,
    64
   ],
   "params": 55936,
   "channels": [
    16,
    62,
    54,
    5,
    41,
    59
   ],
   "maps": "images/lab/mobilenetv2_block_7_add.jpg"
  },
  {
   "name": "block_8_add",
   "label": "block 8",
   "shape": [
    14,
    14,
    64
   ],
   "params": 55936,
   "channels": [
    16,
    53,
    41,
    62,
    54,
    5
   ],
   "maps": "images/lab/mobilenetv2_block_8_add.jpg"
  },
  {
   "name": "block_9_add",
   "label": "block 9",
   "shape": [
    14,
    14,
    64
   ],
   "params": 55936,
   "channels": [
    16,
    53,
    62,
    54,
    59,
    41
   ],
   "maps": "images/lab/mobilenetv2_block_9_add.jpg"
  },
  {
   "name": "block_10_project_BN",
   "label": "block 10",
   "shape": [
    14,
    14,
    96
   ],
   "params": 68352,
   "channels": [
    50,
    82,
    65,
    22,
    70,
    18
   ],
   "maps": "images/lab/mobilenetv2_block_10_project_BN.jpg"
  },
  {
   "name": "block_11_add",
   "label": "block 11",
   "shape": [
    14,
    14,
    96
   ],
   "params": 120768,
   "channels": [
    50,
    82,
    22,
    27,
    60,
    18
   ],
   "maps": "images/lab/mobilenetv2_block_11_add.jpg"
  },
  {
   "name": "block_12_add",
   "label": "block 12",
   "shape": [
    14,
    14,
    96
   ],
   "params": 120768,
   "channels": [
    50,
    82,
    86,
    62,
    22,
    48
   ],
   "maps": "images/lab/mobilenetv2_block_12_add.jpg"
  },
  {
   "name": "block_13_project_BN",
   "label": "block 13",
   "shape": [
    7,
    7,
    160
   ],
   "params": 157888,
   "channels": [
    70,
    84,
    104,
    76,
    3,
    62
   ],
   "maps": "images/lab/mobilenetv2_block_13_project_BN.jpg"
  },
  {
   "name": "block_14_add",
   "label": "block 14",
   "shape": [
    7,
    7,
    160
   ],
   "params": 324160,
   "channels": [
    70,
    122,
    76,
    129,
    106,
    140
   ],
   "maps": "images/lab/mobilenetv2_block_14_add.jpg"
  },
  {
   "name": "block_15_add",
   "label": "block 15",
   "shape": [
    7,
    7,
    160
   ],
   "params": 324160,
   "channels": [
    70,
    18,
    119,
    21,
    129,
    139
   ],
   "maps": "images/lab/mobilenetv2_block_15_add.jpg"
  },
  {
   "name": "block_16_project_BN",
   "label": "block 16",
   "shape": [
    7,
    7,
    320
   ],
   "params": 478400,
   "channels": [
    286,
    24,
    249,
    187,
    91,
    92
   ],
   "maps": "images/lab/mobilenetv2_block_16_project_BN.jpg"
  },
  {
   "name": "out_relu",
   "label": "last conv 1×1",
   "shape": [
    7,
    7,
    1280
   ],
   "params": 414720,
   "channels": [
    558,
    716,
    114,
    856,
    905,
    510
   ],
   "maps": "images/lab/mobilenetv2_out_relu.jpg"
  },
  {
   "name": "global_average_pooling2d",
   "label": "global average pool",
   "shape": [
    1280
   ],
   "params": 0,
   "maps": "images/lab/mobilenetv2_global_average_pooling2d.jpg"
  },
  {
   "name": "predictions",
   "label": "softmax",
   "shape": [
    1000
   ],
   "params": 1281000
  }
 ],
 "top5": [
  [
   "sports car",
   0.9089
  ],
  [
   "racer",
   0.0421
  ],
  [
   "car wheel",
   0.0164
  ],
  [
   "convertible",
   0.002
  ],
  [
   "passenger car",
   0.0017
  ]
 ],
 "cam": "images/lab/mobilenetv2_cam.jpg",
 "inside": {
  "rows": [
   {
    "step": "1. expand 1×1",
    "shape": [
     56,
     56,
     144
    ],
    "channels": [
     68,
     120,
     37,
     24,
     50,
     10
    ],
    "maps": "images/lab/mobilenetv2_inside_1.jpg"
   },
   {
    "step": "2. depthwise 3×3",
    "shape": [
     28,
     28,
     144
    ],
    "channels": [
     81,
     82,
     5,
     2,
     77,
     127
    ],
    "maps": "images/lab/mobilenetv2_inside_2.jpg"
   },
   {
    "step": "3. project 1×1",
    "shape": [
     28,
     28,
     32
    ],
    "channels": [
     14,
     13,
     6,
     18,
     21,
     16
    ],
    "maps": "images/lab/mobilenetv2_inside_3.jpg"
   }
  ],
  "params": {
   "expand": 3456,
   "depthwise": 1296,
   "project": 4608
  }
 }
};
