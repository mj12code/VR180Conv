# Distance and angle in VR180: what the parameters mean, seen on sample.png

This document explains what decides where a person appears in a VR180 image, how large they look and how deep they look, using only the pair of images below.

| | File | Size |
|---|---|---|
| Input | `sample/sample.png` | 1024x1536 |
| Output | `outputs/sample_LR_180.jpg` | 4320x2160 (2160x2160 per eye) |

The output is the input converted with the default settings (`cli.py sample/sample.png` gives the same image).

![Input and output](../images/en/sample_pair.jpg)

The numbers and figures in this document were measured with `tools/sample_report.py` (see "7. How to measure again").

## Summary

- The person, about 0.9 m away in the photo (the distance after matching the face size to an adult's), is moved closer until the nearest point (the skirt around the knee) is 0.60 m away.
- The face is 0.75 m from the eyes and looks 12.9° tall. This is the angle at which you would see the real size of the face (0.169 m) from that distance.
- The throat comes to eye level (latitude 0°).
- Pasted on a sphere and looked at eye, chest and waist, the width ratios match the input's ratios within 3.6%.
- The distances obtained from the left-right shift (parallax) of the two eyes match the placed distances within about 1 cm (differences of 0.1 to 0.7 cm).

## 1. A VR180 image records only "angles"

![The left eye and the angle grid](../images/en/sample_equirect_grid.png)

- A VR180 side-by-side image has **the left eye on the left half and the right eye on the right half**.
- The image of one eye covers a range of **180° across and 180° down**, unfolded into one picture with the equirectangular projection. The horizontal direction is the left-right angle (longitude) and the vertical direction is the up-down angle (latitude).
- Seen flat it looks distorted, but **pasted on the inside of a sphere and viewed from the centre, it is a picture without distortion**. The Quest 3 shows it that way.
- This range is **always 180° x 180°**, whatever the output resolution. In sample_LR_180.jpg (2160 px per eye), 1 px = 0.083°.
- Of that, the Quest 3 shows only about 110° x 96° in the middle at one time.

The person in sample_LR_180.jpg spans latitude +20.2° (top of the head) to -39.2° (skirt hem) and longitude -20° to +21° (left eye). The coloured lines in the figure above are the eye, chest and waist heights whose widths are measured later.

What one eye's image records is only "which direction shows what", and it holds **no information about distance**. The viewer's main cues for distance are these two.

1. **The left-right shift of the images (parallax)**: the nearer something is, the larger the difference between the directions in which the two eyes see it.
2. **Apparent size**: for something whose size you know, such as a face, the distance is guessed from how many degrees it spans.

## 2. Distance is conveyed by the shift between the two eyes

![Left-right shift of the face](../images/en/sample_disparity.jpg)

If the left-eye and right-eye images are placed side by side at the same longitude, the face is further to the right in the left-eye image. The left eye is a little to the left of the face, so the face appears to the right, and in the right eye it appears to the left.

When two eyes (distance between them IPD = 63 mm) look at the same point, the angle θ between the two lines of sight is decided by the forward distance D to the point.

```
θ = 2·atan(IPD / 2D)        D = (IPD / 2) / tan(θ / 2)
```

![Distance and the angle between the eyes](../images/en/sample_vergence.png)

Matching textured points at the eye, chest and waist heights (the brow, the curve of the chest and the belt buckle) between the left-eye and right-eye images of sample_LR_180.jpg gives this.

| Place | Left-right shift | Angle θ | Distance from θ | Placed distance |
|---|---|---|---|---|
| Eyes (brow) | 58 px | 4.83° | 0.75 m | 0.74 m |
| Chest (curve of the chest) | 60 px | 5.00° | 0.72 m | 0.72 m |
| Waist (belt buckle) | 57 px | 4.75° | 0.76 m | 0.76 m |

The curve of the chest is the nearest; the brow is 2 cm behind it and the buckle 4 cm behind it. The viewer feels this difference in depth as parallax.

## 3. From sample.png to sample_LR_180.jpg

1. **Make it 3D**: MoGe-3 estimates a 3D point cloud and the field of view of the camera that took the photo. sample.png is a camera of 33.3° wide and 48.3° tall; as estimated, the head is about 1.17 m away and the nearest point is 0.98 m away.
2. **Match the face size**: The size MoGe estimates runs large on faces. Every point is multiplied, about the camera, by the factor that makes the length from the middle of the eyes to the middle of the mouth an adult's size (66 mm). For sample.png, MoGe's estimate was equivalent to 85 mm, so the factor is 0.774. The factor that the distance between the eyes (63 mm) asks for was 0.79 times that. If it falls outside 0.75 to 1.33 times, a warning says the depth of a landmark is doubtful. Which point is seen in which direction does not change. After the correction, the head is about 0.91 m away and the body is 0.81 m tall.
3. **Cut out**: BiRefNet cuts out the person. The background (the inside of the café) disappears and becomes the default background colour (slate blue-grey). 2% to 98% of the cut-out person is 0.76 to 1.04 m away; the nearest point is at 0.70 m and the farthest at 1.11 m.
4. **Move closer**: The nearest point (the point at the nearest 2% of depth; around the knee, the skirt in sample.png) is 0.76 m away. So that it is 0.60 m, **every point of the body is moved the same 0.158 m** closer along its own photo ray.
   - It is a move along rays, so the direction seen from the middle of the two eyes stays as in the photo.
   - After the move, the depth differences between the nose and the cheek, and between the chest and the head, remain the estimated real sizes (in metres).
5. **Widen the angles**: The real height of the face (the detected face box) is 0.169 m, and after the move it is 0.75 m away. A real face seen from the front should look 12.9° tall, but in the photo it is only 10.3°. So **all the angles of the photo are widened 1.249 times**. The face in the output is 12.9°, which looks life size. One factor widens everything, so the aspect ratio of the input does not change.
6. **Decide the height**: The throat (7.49° of latitude above the centre in the photo) is put at eye level (0°). The centre of the head comes to latitude +15.4°, 0.776 m from the eyes, at longitude +0.38°.
7. **Draw with both eyes**: The directions seen from the two eyes (63 mm apart) are drawn into a 180° x 180° equirectangular image for each. The latitude is the same for both eyes, and only the longitude shifts, according to the distance to the point. The nearer the point, the larger the shift (see "2. Distance is conveyed by the shift between the two eyes").

## 4. Parameters

| Setting | Meaning | Value in sample_LR_180.jpg |
|---|---|---|
| Distance | Forward distance (m) from the eyes to the nearest point in the photo. The nearer it is, the larger it looks and the stronger the parallax. | 0.60 m (default) |
| Up-down angle | Height (degrees) at which the throat is seen. 0 is eye level; negative is below the line of sight. | 0° (automatic) |
| Left-right angle | Left-right direction (degrees) in which the head is seen. | +0.38° (automatic; the position of the head in the photo) |
| Size | Multiplier relative to life size. | 1 (automatic) |
| Relief | How much of the estimated depth is used. 1 is the estimated real depth, 0 is flat. | 1.0 (default) |
| Eye spacing | Distance between the eyes (mm, 60 to 65) used for the parallax. Use the same value as the Quest 3's IPD setting. If the viewer's eyes are farther apart than the picture assumes, everything looks nearer and smaller; if they are closer, it looks farther and larger. | 63 mm (default) |
| Output resolution | Size of the square of one eye. The angles seen do not change, only the fineness. | 4320x2160 (default) |

The angle-widening factor (1.249) and the distance moved closer (0.158 m) are not settings; they are decided automatically from "Distance" and the photo. The factor that matches the face size (0.774) is also decided automatically from the photo. "Size" is a multiplier relative to life size applied after that.

## 5. Check it on a sphere

Whether the output has a natural size, as if seen by human eyes, is checked by pasting the VR180 image on the inside of a sphere, looking from its centre toward eye, chest and waist height, and comparing the widths seen there with the ratios of the widths in the input image.

![Looking at the eyes, chest and waist from the centre of the sphere](../images/en/sample_sphere_views.jpg)

The figure above pastes the left-eye image on a sphere and looks at eye, chest and waist height from the centre with a 60° lens. The coloured lines are the heights at which the width of the person was measured. On a sphere, a line of the same latitude looks bowed when you look down.

The width seen is the angle between the two directions of the person's left and right ends at that latitude. The longitude difference does not become the width seen as it is; the farther the latitude is above or below eye level, the narrower it gets (close to longitude difference × cos(latitude)).

| Height | Input row | Input width | Input ratio | Output latitude | Width seen, left eye | Left-eye ratio | Width seen, right eye | Right-eye ratio |
|---|---|---|---|---|---|---|---|---|
| Eyes | 271 | 471 px | 1.000 | +10.8° | 18.7° | 1.000 | 19.0° | 1.000 |
| Chest | 900 | 667 px | 1.416 | -14.8° | 27.1° | 1.448 | 27.9° | 1.467 |
| Waist | 1225 | 695 px | 1.476 | -27.9° | 27.7° | 1.477 | 27.5° | 1.450 |

- A ratio is the width with the width at eye height as 1. The differences from the input's ratio are +2.3% (left eye) to +3.6% (right eye) at the chest, and +0.1% (left eye) to -1.8% (right eye) at the waist.
- The width at eye height includes the hair. The widths at the chest and waist include the right arm held against the chin and the elbow resting on the table.
- The left and right eyes differ a little in width because the two eyes see the head from slightly different positions.

The vertical position is checked too. Mapping the top and bottom of the person in the input to output rows with the placement calculation gives rows 836 and 1550, which match rows 837 to 1550, where the person actually is in the output, within 1 px.

## 6. Handling depth boundaries

At a boundary where the depth changes a lot, such as hair and face, or collar and neck, drawing it as one surface stretches the edge in one eye and shrinks it in the other. So the boundary (`layers.py`) is divided into a near surface and a far surface.

- The boundary is found from the depth step itself. The colour edges of the photo are not looked at. A step turns into an in-between depth over 4 to 7 px, so those pixels are pushed to either the near or the far side.
- The far surface is extended under the edge of the near one. Its depth is made from far pixels only, and its colour with LaMa, which sees only far pixels.
- For the near surface, ViTMatte estimates the transparency only on the 3 px on each side of the boundary, and it is laid over the far surface as the near edge.
- The two surfaces are made once, in the coordinates of the photo. The left and right eyes see the same far colour, so skin is never stretched in only one eye.
- A surface that recedes diagonally, such as a hat brim, changes its depth inside a window as much as a step does. Its own slope (the lowest 25% of the depth differences between neighbouring pixels) is subtracted before a step is judged, so the brim does not become a step.
- Only where the near and far colours differ (6 to 18 or more in CIE Lab) is the edge transparency left to ViTMatte. Where the colours are close, such as over dark lace, the near and far sides of the depth are used as they are.
- Before giving it to LaMa, the inside of the hole is filled with the colour of the nearest pixel outside the hole, and the image is padded to a multiple of 8 without being reduced (it is reduced only when a cropped side is longer than 1024 px). When the near colour inside the hole mixed into the far pixels around it, a pale rim appeared along the outline of the cheek.
- Relief smaller than 2 cm (1 px of parallax) is not taken as a step. The inside of the eyes, nose and mouth (the convex hull of the landmarks of the face detection) is not divided either. Pixels more than 4 cm behind the eyes or nose (the hair behind the face) are not counted as inside it. Dividing there, where the far eye is hidden by the nose in a turned face, would invent the hidden part, and the eye turned white or a black line ran along the bridge of the nose. Around the cheeks, chin and ears, boundaries are divided like any other.

## 7. How to measure again

Remake `outputs/sample_LR_180.jpg` first, then run the measuring tool. The figures are written to `docs/images/ja/sample_*.{jpg,png}` and the numbers to `docs/data/sample_measure.json`. The English figures are written to `docs/images/en/` with `--lang en` (`--lang all` for both).

```powershell
.\.venv\Scripts\python.exe cli.py sample/sample.png -o outputs
.\.venv\Scripts\python.exe -m tools.sample_report
```

```bash
.venv/bin/python cli.py sample/sample.png -o outputs
.venv/bin/python -m tools.sample_report
```

`--marks` changes the rows whose widths are compared and the points whose parallax is measured (the default is `eyes=610:271,chest=560:900,waist=600:1225`; in `x:y`, y is the row and x is a textured point on that row).

## 8. Notes

- The background disappears. Nothing is drawn outside the photo or behind the person.
- Parts that cannot be seen (such as behind the hair at the side of the face) are not made up; they are filled with colour extended from the far pixels of the boundary.
- Where the photo is cut off at its edge (the skirt hem in sample.png), the picture is blurred away.
- The depth is an estimate by MoGe-3. It can be wrong in fine details of hair and clothes. When the front-to-back differences are too large, lower "Relief".
