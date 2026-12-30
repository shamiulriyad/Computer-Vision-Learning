window.LAB = window.LAB || {};
window.LAB['vgg16'] = {
 "total": 138357544,
 "input": 224,
 "layers": [
  {
   "name": "block1_conv1",
   "shape": [
    224,
    224,
    64
   ],
   "params": 1792,
   "zeros": 0.487,
   "channels": [
    29,
    19,
    61,
    16,
    59,
    8
   ],
   "maps": "images/lab/vgg16_block1_conv1.jpg"
  },
  {
   "name": "block1_conv2",
   "shape": [
    224,
    224,
    64
   ],
   "params": 36928,
   "zeros": 0.313,
   "channels": [
    45,
    18,
    31,
    61,
    49,
    52
   ],
   "maps": "images/lab/vgg16_block1_conv2.jpg"
  },
  {
   "name": "block1_pool",
   "shape": [
    112,
    112,
    64
   ],
   "params": 0,
   "zeros": 0.178,
   "channels": [
    45,
    18,
    31,
    61,
    49,
    52
   ],
   "maps": "images/lab/vgg16_block1_pool.jpg"
  },
  {
   "name": "block2_conv1",
   "shape": [
    112,
    112,
    128
   ],
   "params": 73856,
   "zeros": 0.35,
   "channels": [
    20,
    71,
    88,
    80,
    12,
    3
   ],
   "maps": "images/lab/vgg16_block2_conv1.jpg"
  },
  {
   "name": "block2_conv2",
   "shape": [
    112,
    112,
    128
   ],
   "params": 147584,
   "zeros": 0.527,
   "channels": [
    56,
    125,
    77,
    27,
    48,
    20
   ],
   "maps": "images/lab/vgg16_block2_conv2.jpg"
  },
  {
   "name": "block2_pool",
   "shape": [
    56,
    56,
    128
   ],
   "params": 0,
   "zeros": 0.311,
   "channels": [
    56,
    125,
    27,
    77,
    48,
    20
   ],
   "maps": "images/lab/vgg16_block2_pool.jpg"
  },
  {
   "name": "block3_conv1",
   "shape": [
    56,
    56,
    256
   ],
   "params": 295168,
   "zeros": 0.495,
   "channels": [
    87,
    189,
    60,
    183,
    25,
    135
   ],
   "maps": "images/lab/vgg16_block3_conv1.jpg"
  },
  {
   "name": "block3_conv2",
   "shape": [
    56,
    56,
    256
   ],
   "params": 590080,
   "zeros": 0.508,
   "channels": [
    62,
    113,
    142,
    127,
    45,
    133
   ],
   "maps": "images/lab/vgg16_block3_conv2.jpg"
  },
  {
   "name": "block3_conv3",
   "shape": [
    56,
    56,
    256
   ],
   "params": 590080,
   "zeros": 0.69,
   "channels": [
    220,
    85,
    206,
    141,
    156,
    169
   ],
   "maps": "images/lab/vgg16_block3_conv3.jpg"
  },
  {
   "name": "block3_pool",
   "shape": [
    28,
    28,
    256
   ],
   "params": 0,
   "zeros": 0.504,
   "channels": [
    220,
    85,
    141,
    206,
    169,
    75
   ],
   "maps": "images/lab/vgg16_block3_pool.jpg"
  },
  {
   "name": "block4_conv1",
   "shape": [
    28,
    28,
    512
   ],
   "params": 1180160,
   "zeros": 0.665,
   "channels": [
    435,
    505,
    302,
    382,
    236,
    468
   ],
   "maps": "images/lab/vgg16_block4_conv1.jpg"
  },
  {
   "name": "block4_conv2",
   "shape": [
    28,
    28,
    512
   ],
   "params": 2359808,
   "zeros": 0.71,
   "channels": [
    462,
    350,
    249,
    10,
    71,
    136
   ],
   "maps": "images/lab/vgg16_block4_conv2.jpg"
  },
  {
   "name": "block4_conv3",
   "shape": [
    28,
    28,
    512
   ],
   "params": 2359808,
   "zeros": 0.861,
   "channels": [
    28,
    174,
    300,
    87,
    160,
    4
   ],
   "maps": "images/lab/vgg16_block4_conv3.jpg"
  },
  {
   "name": "block4_pool",
   "shape": [
    14,
    14,
    512
   ],
   "params": 0,
   "zeros": 0.733,
   "channels": [
    28,
    174,
    300,
    87,
    160,
    196
   ],
   "maps": "images/lab/vgg16_block4_pool.jpg"
  },
  {
   "name": "block5_conv1",
   "shape": [
    14,
    14,
    512
   ],
   "params": 2359808,
   "zeros": 0.777,
   "channels": [
    390,
    125,
    42,
    150,
    252,
    244
   ],
   "maps": "images/lab/vgg16_block5_conv1.jpg"
  },
  {
   "name": "block5_conv2",
   "shape": [
    14,
    14,
    512
   ],
   "params": 2359808,
   "zeros": 0.798,
   "channels": [
    341,
    110,
    324,
    469,
    116,
    167
   ],
   "maps": "images/lab/vgg16_block5_conv2.jpg"
  },
  {
   "name": "block5_conv3",
   "shape": [
    14,
    14,
    512
   ],
   "params": 2359808,
   "zeros": 0.946,
   "channels": [
    184,
    404,
    206,
    339,
    225,
    366
   ],
   "maps": "images/lab/vgg16_block5_conv3.jpg"
  },
  {
   "name": "block5_pool",
   "shape": [
    7,
    7,
    512
   ],
   "params": 0,
   "zeros": 0.902,
   "channels": [
    184,
    404,
    206,
    339,
    366,
    225
   ],
   "maps": "images/lab/vgg16_block5_pool.jpg"
  },
  {
   "name": "fc1",
   "shape": [
    4096
   ],
   "params": 102764544,
   "zeros": 0.805,
   "maps": "images/lab/vgg16_fc1.jpg"
  },
  {
   "name": "fc2",
   "shape": [
    4096
   ],
   "params": 16781312,
   "zeros": 0.785,
   "maps": "images/lab/vgg16_fc2.jpg"
  },
  {
   "name": "predictions",
   "shape": [
    1000
   ],
   "params": 4097000,
   "zeros": 0.0
  }
 ],
 "top5": [
  [
   "sports car",
   0.9494
  ],
  [
   "car wheel",
   0.0233
  ],
  [
   "racer",
   0.0128
  ],
  [
   "convertible",
   0.0111
  ],
  [
   "grille",
   0.0029
  ]
 ],
 "cam": "images/lab/vgg16_cam.jpg",
 "filters": "images/lab/vgg16_first_filters.jpg"
};
