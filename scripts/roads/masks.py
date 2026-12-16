"""Фрагмент генератора повреждений. Маска, смешивание с покрытием и границы."""
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy.spatial import Voronoi

SIZE = {'D00': (42, 127), 'D10': (146, 34), 'D20': (130, 102), 'D40': (46, 26)}
SCALE = 2


def jagged_line(start, finish, rng, steps, jitter):
    a = np.asarray(start)
    b = np.asarray(finish)
    line = []
    for i in range(steps + 1):
        middle = a + (b - a) * (i / steps)
        if 0 < i < steps:
            middle += np.array([rng.normal(0, jitter), rng.normal(0, jitter)])
        line.append(tuple(middle))
    return line


def crack(draw, width, height, rng, label, lean):
    if label == 'D00':
        start = (width * (0.50 - lean * 0.34), height * 0.08)
        finish = (width * (0.50 + lean * 0.28), height * 0.92)
    else:
        start = (width * 0.07, height * rng.uniform(0.38, 0.58))
        finish = (width * 0.93, height * rng.uniform(0.42, 0.68))
    size = min(width, height)
    path = jagged_line(start, finish, rng, 16, size * rng.uniform(0.014, 0.05))
    thickness = rng.uniform(1.3, 3.3) * SCALE
    for i, (a, b) in enumerate(zip(path, path[1:])):
        width_at_point = max(1, round(thickness * (0.72 + 0.5 * math.sin(math.pi*i/16)) * rng.uniform(0.6, 1.15)))
        draw.line([a, b], fill=int(rng.uniform(175, 255)), width=width_at_point)
    for index in rng.choice(np.arange(4, 13), size=int(rng.integers(1, 4)), replace=False):
        x, y = path[index]
        side = rng.choice([-1, 1])
        end = (x + side * size * rng.uniform(0.16, 0.42), y + size * rng.uniform(-0.25, 0.25))
        if label == 'D10':
            end = (x + size * rng.uniform(-0.35, 0.35), y + side * size * rng.uniform(0.18, 0.42))
        draw.line(jagged_line((x,y), end, rng, 5, size * 0.025), fill=int(rng.uniform(105, 175)), width=SCALE)


def crack_network(image, draw, width, height, rng):
    x_count, y_count = int(rng.integers(4, 7)), int(rng.integers(3, 6))
    sites = np.array([(width * (x + rng.uniform(0.03, 0.97)) / x_count,
                       height * (y + rng.uniform(0.03, 0.97)) / y_count)
                      for y in range(y_count) for x in range(x_count)])
    diagram = Voronoi(sites)
    for region in diagram.ridge_vertices:
        if -1 in region:
            continue
        # Vertices of adjacent cells meet; local jitter creates breaks in the otherwise regular edges.
        a, b = diagram.vertices[region]
        midpoint = (a + b) / 2
        if ((midpoint[0]/width - 0.5) / 0.43)**2 + ((midpoint[1]/height - 0.5) / 0.43)**2 > 1:
            continue
        draw.line(jagged_line(a, b, rng, 5, min(width, height) * 0.018),
                  fill=int(rng.uniform(140, 250)), width=int(rng.integers(2, 6)))
    gate = Image.new('L', image.size)
    ImageDraw.Draw(gate).ellipse((width*0.04, height*0.05, width*0.96, height*0.95), fill=255)
    return np.minimum(np.asarray(image), np.asarray(gate))


def pothole(draw, width, height, rng):
    vertices = []
    for index in range(25):
        angle = math.tau * index / 25
        r = rng.uniform(0.72, 1.0)
        vertices.append((width * (0.50 + 0.44 * r * math.cos(angle)),
                         height * (0.50 + 0.41 * r * math.sin(angle))))
    draw.polygon(vertices, fill=235)
    draw.line(vertices + vertices[:1], fill=185, width=SCALE)


def defect_mask(label, width, height, rng, lean):
    large = Image.new('L', (width * SCALE, height * SCALE))
    draw = ImageDraw.Draw(large)
    if label == 'D40':
        pothole(draw, *large.size, rng)
    elif label == 'D20':
        large = Image.fromarray(crack_network(large, draw, *large.size, rng))
    else:
        crack(draw, *large.size, rng, label, lean)
    return np.asarray(large.resize((width, height), Image.Resampling.LANCZOS))


def blend_patch(road, mask, label, rng, faint):
    alpha = mask.astype(np.float32) / 255.0
    soft = np.asarray(Image.fromarray(mask).filter(ImageFilter.GaussianBlur(radius=1.1)),
                      dtype=np.float32) / 255.0
    # Keep the existing asphalt texture under the defect and vary the material inside it.
    strength = rng.uniform(0.18, 0.32) if faint else rng.uniform(0.34, 0.55)
    if label == 'D40':
        strength += 0.10
    noisy = np.clip(rng.normal(0.91, 0.13, size=mask.shape), 0.48, 1.12)
    shade = np.clip((alpha * 0.85 + soft * 0.15) * noisy * strength, 0.0, 0.92)
    patch = road.astype(np.float32) * (1.0 - shade[..., None])
    if label == 'D40':
        lip = np.clip(np.roll(soft, 1, axis=0) - alpha, 0, 1) * rng.uniform(16, 29)
        lip[0, :] = 0
        slope = np.clip(alpha - np.roll(soft, -2, axis=0), 0, 1)
        gravel = np.clip(rng.normal(0, 14, size=mask.shape), -17, 26) * alpha
        patch += (lip + gravel - 12 * slope)[..., None]
    return np.clip(np.rint(patch), 0, 255).astype(np.uint8)


def bbox(mask):
    y, x = np.where(mask >= 32)
    return [int(x.min()), int(y.min()), int(x.max())+1, int(y.max())+1] if x.size else None
