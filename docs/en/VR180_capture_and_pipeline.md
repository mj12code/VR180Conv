# How a VR180 camera shoots a person, and how a flat photo is converted

Using only the pair of images below, this document shows two things in pictures.

| | File |
|---|---|
| Input | `sample/sample.png` (1024x1536) |
| Output | `outputs/sample_LR_180.jpg` (4320x2160; the input converted with the default settings) |

1. How a VR180 camera turns the circles of its fisheye lenses into an equirectangular image when it shoots a person.
2. The actual order in which this app makes sample_LR_180.jpg from sample.png.

At the end, the output is pasted onto a sphere and compared with the input. Every number in the figures was calculated for this one pair.

## 1. A VR180 camera shoots a person

![From two fisheye circles to an equirectangular image](../images/en/pipe_capture.png)

① A VR180 camera has one fisheye lens on the left and one on the right. They are about 6 cm apart, close to the distance between human eyes. Each lens records the light of the front hemisphere (up to 90° from straight ahead).

② The lens of one eye records that light inside a circle. The centre of the circle is straight ahead, and the distance from the centre is how many degrees the light is off from straight ahead (equidistant projection). The circle in the figure is the left eye of sample_LR_180.jpg redrawn into a fisheye circle by this rule. It is not the circle a camera actually saves, but it draws the same rays.

③ The circle is unfolded into a square whose horizontal axis is longitude and whose vertical axis is latitude. One eye covers 180° across and 180° down. The top edge is straight up, the horizontal centre line is eye level, and the bottom edge is straight down. The Quest pastes this square on the inside of a sphere and shows it from the centre of the sphere. Seen from the centre, the distortion of the circle and the square goes away. The black parts at the left and right edges are the rims of the lenses.

Horizon levelling rotates the picture around the roll axis so the horizon is horizontal. It does not enlarge a person to life size or tilt them upright. The direction of every ray stays as the lens recorded it.

## 2. The order this app follows

A VR180 camera shoots with two lenses placed in front of a person. This app estimates the 3D shape of the person from a flat photo, places that person in front of the viewer, and draws the same picture two lenses would have shot.

The coloured points in the figures are these five places in the photo.

| Point | Place in the photo |
|---|---|
| Brow | Between the eyes |
| Throat | A little below the chin (0.2 face heights below the bottom of the face box) |
| Chest | The curve of the chest |
| Buckle | The belt buckle |
| Skirt hem | The skirt, cut off at the bottom edge of the photo |

### ① Read the flat photo ② Cut out the person, get the distances, and match the face size

![Input, cut-out, and distance from the camera](../images/en/pipe_input_depth.jpg)

The input is the flat photo as it is. At this stage there is no depth and there are no left and right eyes.

BiRefNet cuts out the person. At the same time MoGe-3 estimates, for every remaining pixel, its position in metres as seen from the camera that took the photo, and the field of view of that camera. The camera of sample.png was estimated at 33.3° wide and 48.3° tall.

The size MoGe estimates runs large on faces. So when a face is found, every point is multiplied, about the camera, by the factor that makes the length from the middle of the eyes to the middle of the mouth an adult's size (66 mm). For sample.png, MoGe's estimate was equivalent to 85 mm, so the factor is 0.774. Which point is seen in which direction does not change; only distance and size become 0.774 times.

The figure on the right shows the forward distance from the camera after this correction as colour. The skirt around the knee is the nearest (about 0.75 m) and the hair on the right is the farthest (about 1.05 m).

### ③ Move every point closer along its photo ray

![Moving closer along the photo rays](../images/en/pipe_step3_move.png)

From here on, the origin is not the camera that took the photo but the middle of the viewer's eyes. If the positions in the photo were placed in front of the eyes as they are, the person would be almost 1 m away.

So **every point is moved the same 15.8 cm** closer along its own photo ray, so that the nearest point (the point at the nearest 2%) is 0.60 m away.

| Point | Forward distance in the photo | After moving closer |
|---|---|---|
| Brow | 0.897 m | 0.739 m |
| Throat | 0.969 m | 0.811 m |
| Chest | 0.877 m | 0.719 m |
| Buckle | 0.916 m | 0.758 m |
| Skirt hem | 0.729 m | 0.572 m |

- Points move along their rays, so the direction seen from the middle of the eyes stays as in the photo. In the figure, the hollow circle (position in the photo) and the filled circle (moved position) lie on the same line. The grey dots are the person as in the photo and the coloured dots are the person after moving closer.
- Every point moves the same distance, so the differences in depth stay in metres. The chest is 2 cm nearer than the brow, and the skirt hem is 17 cm nearer.

### ④ Put the throat at eye level and widen the angles

![Putting the throat at eye level and widening the angles](../images/en/pipe_step4_widen.png)

Just moving closer leaves the person at the same angular size as in the photo, which looks smaller than the real person. The height of the face (the detected face box) is 0.169 m in real size after matching the face size. After the move it is 0.75 m away, so a real face would look 12.9° tall. The face in the photo is only 10.3°.

So **all the angles of the photo are widened 1.249 times**. The centre of the widening is the throat, which is 7.49° of latitude above the centre in the photo.

```
latitude = (photo latitude − 7.49°) × 1.249
```

| Point | Photo latitude | Latitude after widening |
|---|---|---|
| Brow | +16.2° | +10.8° |
| Throat | +7.5° | 0.0° (eye level) |
| Chest | -4.4° | -14.9° |
| Buckle | -14.9° | -28.0° |
| Skirt hem | -24.0° | -39.4° |

- Points move up and down without changing their forward distance. On the right of the figure, the person becomes longer vertically at the same forward distance.
- One factor widens everything, so the aspect ratio of the input does not change.
- The square reaches only straight down (-90°). When a photo's feet would fall below -85°, the whole picture is raised until they fit. The lowest point of sample.png is -39.4°, so it is not raised.

#### The longitude is widened more the farther it is from eye level

![Restoring the width seen to the width in the photo](../images/en/pipe_step4_width.png)

On the sphere, the width seen when looking at a certain latitude is the recorded longitude span times cos(latitude). If only the latitude is widened, places away from eye level look narrow. For example the buckle moves from -14.9° to -28.0°, so if the longitude were also widened only 1.249 times, the width seen would be 0.91 times the width in the photo.

So the longitude is multiplied by `1.249 × cos(photo latitude) / cos(latitude after widening)`. That is 1.22 times for the brow, 1.29 for the chest, 1.37 for the buckle and 1.48 for the skirt hem. Then, whichever height you look at, the width seen is 1.249 times the width in the photo, and the width ratios of the input are kept.

### ⑤ Change only the longitude for the left and right eyes

![Each eye sees the points from its own position](../images/en/pipe_step5_eyes.png)

The latitude is the same for both eyes, as in ④. Only the longitude is changed, to the direction from the position of that eye (31.5 mm to the left or right of the middle of the eyes) to the point.

```
longitude = atan2(point's sideways position − eye's sideways position, point's forward distance)
```

| Point | Forward distance | Left-eye longitude | Right-eye longitude | Left-right difference |
|---|---|---|---|---|
| Brow | 0.739 m | +6.44° | +1.58° | 4.86° |
| Throat | 0.811 m | +5.67° | +1.24° | 4.43° |
| Chest | 0.719 m | +4.59° | -0.42° | 5.01° |
| Buckle | 0.758 m | +6.40° | +1.67° | 4.73° |
| Skirt hem | 0.572 m | +0.22° | -6.07° | 6.29° |

The nearer a point is, the larger the left-right difference. The viewer feels distance from this difference. The relief inside the face (the nose is nearer than the eyes, and so on) also remains in this difference.

![Forward distance and slant distance](../images/en/pipe_step5_forward.png)

The left-right difference is decided by the **forward distance** to the point. The skirt hem is at latitude -39.4°. Its slant distance from the eyes is 0.74 m, but its forward distance is 0.57 m. The lenses of a VR180 camera sit side by side, so an object below the axis also shifts according to its forward distance. If the slant distance were used, the difference would fall to 4.86° and the hem would look farther away than it should.

### ⑥ Connect the points with triangles and draw the square

![Left and right eyes of sample_LR_180.jpg](../images/en/pipe_step6_equirect.jpg)

The points of ⑤ are connected into triangles with their neighbouring pixels. Each point's longitude is put on the horizontal axis of the square and its latitude on the vertical axis, and it is drawn with OpenGL. The figure above overlays the calculated positions (latitude, longitude) of the five points on parts of the left and right eyes of sample_LR_180.jpg. The points sit at the same places in the drawn picture.

- The points shift to the right in the left eye and to the left in the right eye (the brow is +6.4° in the left eye and +1.6° in the right eye).
- A boundary where the depth changes suddenly (hair and face, for example) is divided into two surfaces, a near one and a far one. The far surface extends colour and depth from the far pixels, and the near surface is laid over it with a transparent edge.
- Where the photo is cut off at its edge (the skirt hem), the picture is blurred away.

In the saved JPEG, the left and right eyes are placed side by side and the rims of the lenses are painted black.

![Input and output](../images/en/sample_pair.jpg)

## 3. Paste it on a sphere and compare it with the input

### The width seen when looking at the eyes, chest and waist

![Looking at the eyes, chest and waist from the centre of the sphere](../images/en/sample_sphere_views.jpg)

The left eye of sample_LR_180.jpg is pasted on a sphere, and from the centre the width seen is measured when looking at eye, chest and waist height. The ratios, with the width at eye height as 1, are below (see "5. Check it on a sphere" in [VR180_parameters.md](VR180_parameters.md) for how it is measured).

| Height | Input ratio | Left-eye ratio | Right-eye ratio |
|---|---|---|---|
| Eyes | 1.000 | 1.000 | 1.000 |
| Chest | 1.416 | 1.448 | 1.467 |
| Waist | 1.476 | 1.477 | 1.450 |

At every height the difference from the input is within 3.6%. Without the extra widening of the longitude in ④, the waist would look about 0.91 times as wide.

### Reading back along the input's directions

![The input, and the left eye of the output read back along the input's directions](../images/en/pipe_back_to_photo.jpg)

It can be calculated where each pixel of the input is drawn in the square of the left eye (the left-eye latitude and longitude of ⑤). Reading the left eye of sample_LR_180.jpg back at those positions gives the picture on the right. The colour difference inside the person is 5.3 / 255 on average (the difference comes from JPEG compression and from the interpolation of drawing and reading back).

The shape and the size ratios are the same as the input. The one visible difference is that the skirt hem, cut off at the bottom edge of the photo, is blurred away.

## 4. How to remake the figures

Remake sample_LR_180.jpg first, then run the figure tool. The Japanese figures are written to `docs/images/ja/pipe_*` and the English figures to `docs/images/en/pipe_*` (choose with `--lang ja|en|all`; the default is `ja`). Add `--lang all` to the commands below to make both.

```powershell
.\.venv\Scripts\python.exe cli.py sample/sample.png -o outputs
.\.venv\Scripts\python.exe -m tools.make_pipeline_figures
```

```bash
.venv/bin/python cli.py sample/sample.png -o outputs
.venv/bin/python -m tools.make_pipeline_figures
```

`sample_pair.jpg` and `sample_sphere_views.jpg` are written by `tools/sample_report.py` (see "7. How to measure again" in [VR180_parameters.md](VR180_parameters.md)).
