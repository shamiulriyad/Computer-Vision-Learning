window.LAB = window.LAB || {};
window.LAB['efficientnetb0'] = {
 "total": 5330571,
 "input": 224,
 "layers": [
  {
   "name": "stem_activation",
   "label": "stem conv",
   "shape": [
    112,
    112,
    32
   ],
   "params": 999,
   "channels": [
    21,
    22,
    26,
    15,
    17,
    5
   ],
   "maps": "images/lab/efficientnetb0_stem_activation.jpg"
  },
  {
   "name": "block1a_project_bn",
   "label": "block 1a",
   "shape": [
    112,
    112,
    16
   ],
   "params": 1544,
   "channels": [
    1,
    7,
    14,
    11,
    9,
    2
   ],
   "maps": "images/lab/efficientnetb0_block1a_project_bn.jpg"
  },
  {
   "name": "block2a_project_bn",
   "label": "block 2a",
   "shape": [
    56,
    56,
    24
   ],
   "params": 6436,
   "channels": [
    18,
    13,
    8,
    2,
    0,
    3
   ],
   "maps": "images/lab/efficientnetb0_block2a_project_bn.jpg"
  },
  {
   "name": "block2b_add",
   "label": "block 2b",
   "shape": [
    56,
    56,
    24
   ],
   "params": 11334,
   "channels": [
    18,
    6,
    13,
    15,
    22,
    2
   ],
   "maps": "images/lab/efficientnetb0_block2b_add.jpg"
  },
  {
   "name": "block3a_project_bn",
   "label": "block 3a",
   "shape": [
    28,
    28,
    40
   ],
   "params": 16006,
   "channels": [
    8,
    32,
    10,
    0,
    19,
    7
   ],
   "maps": "images/lab/efficientnetb0_block3a_project_bn.jpg"
  },
  {
   "name": "block3b_add",
   "label": "block 3b",
   "shape": [
    28,
    28,
    40
   ],
   "params": 32330,
   "channels": [
    8,
    32,
    39,
    10,
    5,
    0
   ],
   "maps": "images/lab/efficientnetb0_block3b_add.jpg"
  },
  {
   "name": "block4a_project_bn",
   "label": "block 4a",
   "shape": [
    14,
    14,
    80
   ],
   "params": 38250,
   "channels": [
    56,
    68,
    53,
    59,
    12,
    3
   ],
   "maps": "images/lab/efficientnetb0_block4a_project_bn.jpg"
  },
  {
   "name": "block4b_add",
   "label": "block 4b",
   "shape": [
    14,
    14,
    80
   ],
   "params": 104980,
   "channels": [
    56,
    53,
    59,
    12,
    78,
    3
   ],
   "maps": "images/lab/efficientnetb0_block4b_add.jpg"
  },
  {
   "name": "block4c_add",
   "label": "block 4c",
   "shape": [
    14,
    14,
    80
   ],
   "params": 104980,
   "channels": [
    53,
    78,
    56,
    59,
    12,
    3
   ],
   "maps": "images/lab/efficientnetb0_block4c_add.jpg"
  },
  {
   "name": "block5a_project_bn",
   "label": "block 5a",
   "shape": [
    14,
    14,
    112
   ],
   "params": 128148,
   "channels": [
    34,
    15,
    51,
    92,
    101,
    81
   ],
   "maps": "images/lab/efficientnetb0_block5a_project_bn.jpg"
  },
  {
   "name": "block5b_add",
   "label": "block 5b",
   "shape": [
    14,
    14,
    112
   ],
   "params": 211484,
   "channels": [
    34,
    15,
    51,
    92,
    106,
    101
   ],
   "maps": "images/lab/efficientnetb0_block5b_add.jpg"
  },
  {
   "name": "block5c_add",
   "label": "block 5c",
   "shape": [
    14,
    14,
    112
   ],
   "params": 211484,
   "channels": [
    34,
    15,
    101,
    106,
    51,
    58
   ],
   "maps": "images/lab/efficientnetb0_block5c_add.jpg"
  },
  {
   "name": "block6a_project_bn",
   "label": "block 6a",
   "shape": [
    7,
    7,
    192
   ],
   "params": 265564,
   "channels": [
    149,
    32,
    92,
    182,
    132,
    175
   ],
   "maps": "images/lab/efficientnetb0_block6a_project_bn.jpg"
  },
  {
   "name": "block6b_add",
   "label": "block 6b",
   "shape": [
    7,
    7,
    192
   ],
   "params": 592944,
   "channels": [
    149,
    32,
    92,
    74,
    132,
    182
   ],
   "maps": "images/lab/efficientnetb0_block6b_add.jpg"
  },
  {
   "name": "block6c_add",
   "label": "block 6c",
   "shape": [
    7,
    7,
    192
   ],
   "params": 592944,
   "channels": [
    108,
    74,
    10,
    160,
    32,
    149
   ],
   "maps": "images/lab/efficientnetb0_block6c_add.jpg"
  },
  {
   "name": "block6d_add",
   "label": "block 6d",
   "shape": [
    7,
    7,
    192
   ],
   "params": 592944,
   "channels": [
    108,
    10,
    160,
    74,
    173,
    32
   ],
   "maps": "images/lab/efficientnetb0_block6d_add.jpg"
  },
  {
   "name": "block7a_project_bn",
   "label": "block 7a",
   "shape": [
    7,
    7,
    320
   ],
   "params": 722480,
   "channels": [
    311,
    166,
    196,
    312,
    62,
    92
   ],
   "maps": "images/lab/efficientnetb0_block7a_project_bn.jpg"
  },
  {
   "name": "top_activation",
   "label": "last conv 1×1",
   "shape": [
    7,
    7,
    1280
   ],
   "params": 414720,
   "channels": [
    5,
    366,
    322,
    798,
    1005,
    1017
   ],
   "maps": "images/lab/efficientnetb0_top_activation.jpg"
  },
  {
   "name": "avg_pool",
   "label": "global average pool",
   "shape": [
    1280
   ],
   "params": 0,
   "maps": "images/lab/efficientnetb0_avg_pool.jpg"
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
   0.9038
  ],
  [
   "racer",
   0.0348
  ],
  [
   "car wheel",
   0.0144
  ],
  [
   "convertible",
   0.0058
  ],
  [
   "grille",
   0.0018
  ]
 ],
 "cam": "images/lab/efficientnetb0_cam.jpg",
 "inside": {
  "rows": [
   {
    "step": "before SE",
    "shape": [
     14,
     14,
     480
    ],
    "channels": [
     366,
     57,
     130,
     168,
     70,
     413
    ],
    "maps": "images/lab/efficientnetb0_inside_1.jpg"
   },
   {
    "step": "after SE",
    "shape": [
     14,
     14,
     480
    ],
    "channels": [
     366,
     57,
     130,
     168,
     70,
     413
    ],
    "maps": "images/lab/efficientnetb0_inside_2.jpg"
   }
  ],
  "gates": [
   0.978,
   0.93,
   0.919,
   0.002,
   0.002,
   0.001
  ],
  "gate_min": 0.001,
  "gate_max": 0.978
 }
};
