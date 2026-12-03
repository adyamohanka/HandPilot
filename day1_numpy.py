import numpy as np

# A hand landmark is just numbers: (x, y, z)
landmark = np.array([0.52, 0.31, -0.04])
print("one landmark:", landmark)

# 21 landmarks = 21 rows, 3 columns
hand = np.random.rand(21, 3)
print("shape:", hand.shape)

# wrist is landmark 0, index fingertip is landmark 8
wrist = hand[0]
index_tip = hand[8]

# distance between two points (you'll use this for "pinch" later)
distance = np.linalg.norm(index_tip - wrist)
print("wrist to index tip distance:", distance)
