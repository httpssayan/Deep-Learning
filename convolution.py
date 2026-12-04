import numpy as np
import matplotlib.pyplot as plt

image = np.array([
    [1, 2, 3, 0],
    [4, 5, 6, 1],
    [7, 8, 9, 2],
    [1, 2, 3, 4]
], dtype=float)

kernel = np.array([
    [1, 0],
    [0, 1]
], dtype=float)

def convolution2d(image, kernel, stride=1, padding=0):

    if padding > 0:
        image = np.pad(
            image,
            ((padding, padding), (padding, padding)),
            mode="constant"
        )

    h, w = image.shape
    kh, kw = kernel.shape

    out_h = (h - kh) // stride + 1
    out_w = (w - kw) // stride + 1

    output = np.zeros((out_h, out_w))

    for i in range(out_h):
        for j in range(out_w):

            region = image[
                i*stride:i*stride+kh,
                j*stride:j*stride+kw
            ]

            output[i, j] = np.sum(region * kernel)

    return output

result = convolution2d(
    image,
    kernel,
    stride=1,
    padding=0
)

print("Input Image:")
print(image)

print("\nKernel:")
print(kernel)

print("\nFeature Map:")
print(result)


plt.figure(figsize=(9, 3))

plt.subplot(1, 3, 1)
plt.imshow(image, cmap="gray")
plt.title("Input Image")

plt.subplot(1, 3, 2)
plt.imshow(kernel, cmap="gray")
plt.title("Kernel")

plt.subplot(1, 3, 3)
plt.imshow(result, cmap="gray")
plt.title("Feature Map")

plt.tight_layout()
plt.show()