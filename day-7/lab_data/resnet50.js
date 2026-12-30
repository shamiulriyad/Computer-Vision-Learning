window.LAB = window.LAB || {};
window.LAB['resnet50'] = {
 "total": 25636712,
 "input": 224,
 "layers": [
  {
   "name": "conv1_relu",
   "label": "conv1",
   "shape": [
    112,
    112,
    64
   ],
   "params": 9728,
   "channels": [
    45,
    38,
    13,
    22,
    51,
    15
   ],
   "maps": "images/lab/resnet50_conv1_relu.jpg"
  },
  {
   "name": "pool1_pool",
   "label": "max pool",
   "shape": [
    56,
    56,
    64
   ],
   "params": 0,
   "channels": [
    45,
    51,
    13,
    22,
    38,
    30
   ],
   "maps": "images/lab/resnet50_pool1_pool.jpg"
  },
  {
   "name": "conv2_block1_out",
   "label": "stage 2, block 1",
   "shape": [
    56,
    56,
    256
   ],
   "params": 76928,
   "channels": [
    90,
    132,
    33,
    36,
    176,
    136
   ],
   "maps": "images/lab/resnet50_conv2_block1_out.jpg"
  },
  {
   "name": "conv2_block2_out",
   "label": "stage 2, block 2",
   "shape": [
    56,
    56,
    256
   ],
   "params": 71552,
   "channels": [
    90,
    33,
    132,
    36,
    173,
    116
   ],
   "maps": "images/lab/resnet50_conv2_block2_out.jpg"
  },
  {
   "name": "conv2_block3_out",
   "label": "stage 2, block 3",
   "shape": [
    56,
    56,
    256
   ],
   "params": 71552,
   "channels": [
    90,
    33,
    36,
    132,
    173,
    116
   ],
   "maps": "images/lab/resnet50_conv2_block3_out.jpg"
  },
  {
   "name": "conv3_block1_out",
   "label": "stage 3, block 1",
   "shape": [
    28,
    28,
    512
   ],
   "params": 383232,
   "channels": [
    107,
    182,
    431,
    500,
    312,
    226
   ],
   "maps": "images/lab/resnet50_conv3_block1_out.jpg"
  },
  {
   "name": "conv3_block2_out",
   "label": "stage 3, block 2",
   "shape": [
    28,
    28,
    512
   ],
   "params": 282368,
   "channels": [
    107,
    182,
    431,
    500,
    312,
    226
   ],
   "maps": "images/lab/resnet50_conv3_block2_out.jpg"
  },
  {
   "name": "conv3_block3_out",
   "label": "stage 3, block 3",
   "shape": [
    28,
    28,
    512
   ],
   "params": 282368,
   "channels": [
    431,
    226,
    480,
    358,
    129,
    138
   ],
   "maps": "images/lab/resnet50_conv3_block3_out.jpg"
  },
  {
   "name": "conv3_block4_out",
   "label": "stage 3, block 4",
   "shape": [
    28,
    28,
    512
   ],
   "params": 282368,
   "channels": [
    431,
    226,
    480,
    129,
    138,
    358
   ],
   "maps": "images/lab/resnet50_conv3_block4_out.jpg"
  },
  {
   "name": "conv4_block1_out",
   "label": "stage 4, block 1",
   "shape": [
    14,
    14,
    1024
   ],
   "params": 1520128,
   "channels": [
    273,
    972,
    27,
    831,
    834,
    568
   ],
   "maps": "images/lab/resnet50_conv4_block1_out.jpg"
  },
  {
   "name": "conv4_block2_out",
   "label": "stage 4, block 2",
   "shape": [
    14,
    14,
    1024
   ],
   "params": 1121792,
   "channels": [
    834,
    831,
    568,
    794,
    429,
    273
   ],
   "maps": "images/lab/resnet50_conv4_block2_out.jpg"
  },
  {
   "name": "conv4_block3_out",
   "label": "stage 4, block 3",
   "shape": [
    14,
    14,
    1024
   ],
   "params": 1121792,
   "channels": [
    834,
    492,
    831,
    794,
    568,
    467
   ],
   "maps": "images/lab/resnet50_conv4_block3_out.jpg"
  },
  {
   "name": "conv4_block4_out",
   "label": "stage 4, block 4",
   "shape": [
    14,
    14,
    1024
   ],
   "params": 1121792,
   "channels": [
    492,
    831,
    467,
    794,
    568,
    834
   ],
   "maps": "images/lab/resnet50_conv4_block4_out.jpg"
  },
  {
   "name": "conv4_block5_out",
   "label": "stage 4, block 5",
   "shape": [
    14,
    14,
    1024
   ],
   "params": 1121792,
   "channels": [
    492,
    831,
    568,
    467,
    273,
    857
   ],
   "maps": "images/lab/resnet50_conv4_block5_out.jpg"
  },
  {
   "name": "conv4_block6_out",
   "label": "stage 4, block 6",
   "shape": [
    14,
    14,
    1024
   ],
   "params": 1121792,
   "channels": [
    492,
    1014,
    831,
    156,
    568,
    273
   ],
   "maps": "images/lab/resnet50_conv4_block6_out.jpg"
  },
  {
   "name": "conv5_block1_out",
   "label": "stage 5, block 1",
   "shape": [
    7,
    7,
    2048
   ],
   "params": 6054912,
   "channels": [
    1599,
    124,
    1993,
    2038,
    262,
    1730
   ],
   "maps": "images/lab/resnet50_conv5_block1_out.jpg"
  },
  {
   "name": "conv5_block2_out",
   "label": "stage 5, block 2",
   "shape": [
    7,
    7,
    2048
   ],
   "params": 4471808,
   "channels": [
    457,
    124,
    1599,
    1733,
    532,
    2038
   ],
   "maps": "images/lab/resnet50_conv5_block2_out.jpg"
  },
  {
   "name": "conv5_block3_out",
   "label": "stage 5, block 3",
   "shape": [
    7,
    7,
    2048
   ],
   "params": 4471808,
   "channels": [
    457,
    1077,
    1733,
    1009,
    1301,
    532
   ],
   "maps": "images/lab/resnet50_conv5_block3_out.jpg"
  },
  {
   "name": "avg_pool",
   "label": "global average pool",
   "shape": [
    2048
   ],
   "params": 0,
   "maps": "images/lab/resnet50_avg_pool.jpg"
  },
  {
   "name": "predictions",
   "label": "softmax",
   "shape": [
    1000
   ],
   "params": 2049000
  }
 ],
 "top5": [
  [
   "sports car",
   0.9728
  ],
  [
   "racer",
   0.0173
  ],
  [
   "car wheel",
   0.0051
  ],
  [
   "convertible",
   0.0024
  ],
  [
   "beach wagon",
   0.0013
  ]
 ],
 "cam": "images/lab/resnet50_cam.jpg",
 "inside": {
  "rows": [
   {
    "step": "shortcut x",
    "shape": [
     28,
     28,
     512
    ],
    "channels": [
     431,
     226,
     480,
     358,
     129,
     138
    ],
    "maps": "images/lab/resnet50_inside_1.jpg"
   },
   {
    "step": "F(x)",
    "shape": [
     28,
     28,
     512
    ],
    "channels": [
     431,
     226,
     480,
     358,
     129,
     138
    ],
    "maps": "images/lab/resnet50_inside_2.jpg"
   },
   {
    "step": "output",
    "shape": [
     28,
     28,
     512
    ],
    "channels": [
     431,
     226,
     480,
     358,
     129,
     138
    ],
    "maps": "images/lab/resnet50_inside_3.jpg"
   }
  ],
  "size_x": 835.1,
  "size_f": 598.1
 }
};
