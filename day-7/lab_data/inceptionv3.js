window.LAB = window.LAB || {};
window.LAB['inceptionv3'] = {
 "total": 23851784,
 "input": 299,
 "layers": [
  {
   "name": "activation",
   "label": "stem conv 1",
   "shape": [
    149,
    149,
    32
   ],
   "params": 960,
   "channels": [
    16,
    3,
    5,
    25,
    27,
    19
   ],
   "maps": "images/lab/inceptionv3_activation.jpg"
  },
  {
   "name": "activation_1",
   "label": "stem conv 2",
   "shape": [
    147,
    147,
    32
   ],
   "params": 9312,
   "channels": [
    14,
    0,
    2,
    6,
    1,
    26
   ],
   "maps": "images/lab/inceptionv3_activation_1.jpg"
  },
  {
   "name": "activation_2",
   "label": "stem conv 3",
   "shape": [
    147,
    147,
    64
   ],
   "params": 18624,
   "channels": [
    31,
    13,
    45,
    21,
    11,
    20
   ],
   "maps": "images/lab/inceptionv3_activation_2.jpg"
  },
  {
   "name": "max_pooling2d",
   "label": "stem pool 1",
   "shape": [
    73,
    73,
    64
   ],
   "params": 0,
   "channels": [
    13,
    45,
    49,
    31,
    59,
    20
   ],
   "maps": "images/lab/inceptionv3_max_pooling2d.jpg"
  },
  {
   "name": "activation_3",
   "label": "stem conv 4 (1×1)",
   "shape": [
    73,
    73,
    80
   ],
   "params": 5360,
   "channels": [
    27,
    8,
    62,
    77,
    56,
    36
   ],
   "maps": "images/lab/inceptionv3_activation_3.jpg"
  },
  {
   "name": "activation_4",
   "label": "stem conv 5",
   "shape": [
    71,
    71,
    192
   ],
   "params": 138816,
   "channels": [
    143,
    94,
    114,
    62,
    73,
    184
   ],
   "maps": "images/lab/inceptionv3_activation_4.jpg"
  },
  {
   "name": "max_pooling2d_1",
   "label": "stem pool 2",
   "shape": [
    35,
    35,
    192
   ],
   "params": 0,
   "channels": [
    143,
    94,
    180,
    114,
    150,
    73
   ],
   "maps": "images/lab/inceptionv3_max_pooling2d_1.jpg"
  },
  {
   "name": "mixed0",
   "label": "Inception module 0",
   "shape": [
    35,
    35,
    256
   ],
   "params": 256368,
   "channels": [
    22,
    0,
    11,
    53,
    45,
    110
   ],
   "maps": "images/lab/inceptionv3_mixed0.jpg"
  },
  {
   "name": "mixed1",
   "label": "Inception module 1",
   "shape": [
    35,
    35,
    288
   ],
   "params": 277968,
   "channels": [
    36,
    23,
    51,
    44,
    16,
    60
   ],
   "maps": "images/lab/inceptionv3_mixed1.jpg"
  },
  {
   "name": "mixed2",
   "label": "Inception module 2",
   "shape": [
    35,
    35,
    288
   ],
   "params": 285648,
   "channels": [
    20,
    29,
    93,
    59,
    28,
    72
   ],
   "maps": "images/lab/inceptionv3_mixed2.jpg"
  },
  {
   "name": "mixed3",
   "label": "Inception module 3",
   "shape": [
    17,
    17,
    768
   ],
   "params": 1153920,
   "channels": [
    500,
    509,
    573,
    508,
    539,
    605
   ],
   "maps": "images/lab/inceptionv3_mixed3.jpg"
  },
  {
   "name": "mixed4",
   "label": "Inception module 4",
   "shape": [
    17,
    17,
    768
   ],
   "params": 1298944,
   "channels": [
    66,
    149,
    186,
    24,
    143,
    176
   ],
   "maps": "images/lab/inceptionv3_mixed4.jpg"
  },
  {
   "name": "mixed5",
   "label": "Inception module 5",
   "shape": [
    17,
    17,
    768
   ],
   "params": 1692736,
   "channels": [
    73,
    91,
    117,
    165,
    172,
    32
   ],
   "maps": "images/lab/inceptionv3_mixed5.jpg"
  },
  {
   "name": "mixed6",
   "label": "Inception module 6",
   "shape": [
    17,
    17,
    768
   ],
   "params": 1692736,
   "channels": [
    160,
    126,
    50,
    156,
    571,
    0
   ],
   "maps": "images/lab/inceptionv3_mixed6.jpg"
  },
  {
   "name": "mixed7",
   "label": "Inception module 7",
   "shape": [
    17,
    17,
    768
   ],
   "params": 2143872,
   "channels": [
    283,
    393,
    250,
    533,
    165,
    572
   ],
   "maps": "images/lab/inceptionv3_mixed7.jpg"
  },
  {
   "name": "mixed8",
   "label": "Inception module 8",
   "shape": [
    8,
    8,
    1280
   ],
   "params": 1699584,
   "channels": [
    795,
    905,
    379,
    762,
    8,
    1045
   ],
   "maps": "images/lab/inceptionv3_mixed8.jpg"
  },
  {
   "name": "mixed9",
   "label": "Inception module 9",
   "shape": [
    8,
    8,
    2048
   ],
   "params": 5047872,
   "channels": [
    1215,
    1905,
    1527,
    44,
    1671,
    179
   ],
   "maps": "images/lab/inceptionv3_mixed9.jpg"
  },
  {
   "name": "mixed10",
   "label": "Inception module 10",
   "shape": [
    8,
    8,
    2048
   ],
   "params": 6080064,
   "channels": [
    1006,
    1915,
    2046,
    1076,
    923,
    788
   ],
   "maps": "images/lab/inceptionv3_mixed10.jpg"
  },
  {
   "name": "avg_pool",
   "label": "global average pool",
   "shape": [
    2048
   ],
   "params": 0,
   "maps": "images/lab/inceptionv3_avg_pool.jpg"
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
   0.8275
  ],
  [
   "racer",
   0.0414
  ],
  [
   "car wheel",
   0.0128
  ],
  [
   "grille",
   0.0022
  ],
  [
   "indri",
   0.002
  ]
 ],
 "cam": "images/lab/inceptionv3_cam.jpg",
 "inside": {
  "rows": [
   {
    "step": "1×1 branch",
    "shape": [
     35,
     35,
     64
    ],
    "channels": [
     22,
     0,
     11,
     53,
     45,
     1
    ],
    "maps": "images/lab/inceptionv3_inside_1.jpg"
   },
   {
    "step": "5×5 branch",
    "shape": [
     35,
     35,
     64
    ],
    "channels": [
     46,
     26,
     3,
     32,
     20,
     17
    ],
    "maps": "images/lab/inceptionv3_inside_2.jpg"
   },
   {
    "step": "3×3 + 3×3 branch",
    "shape": [
     35,
     35,
     96
    ],
    "channels": [
     27,
     53,
     76,
     74,
     32,
     46
    ],
    "maps": "images/lab/inceptionv3_inside_3.jpg"
   },
   {
    "step": "pool branch",
    "shape": [
     35,
     35,
     32
    ],
    "channels": [
     24,
     28,
     30,
     3,
     10,
     9
    ],
    "maps": "images/lab/inceptionv3_inside_4.jpg"
   }
  ]
 }
};
