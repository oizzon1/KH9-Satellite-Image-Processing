# Camera Model Initialization for KH-9 Stereo Processing

## Overview

Before bundle adjustment (BA) can refine the geometry of a KH-9 Hexagon
acquisition, an initial camera model must be constructed for each image. We
adopt the **optical-bar (panoramic) camera model**, which is the formulation in
the NASA Ames Stereo Pipeline (ASP) that represents the rotating-optics scanning
geometry of the KH-9 mapping cameras. The model is initialized from the
declassified mission documentation together with the ground-control geometry
recovered during georeferencing, and is then progressively adjusted through
repeated passes of bundle adjustment.

The factors that constitute the camera model fall into five conceptual groups:
the interior orientation, the scan geometry, the platform-motion terms, the
exterior orientation, and the fixed Earth/datum constants. Only a subset of
these is treated as free during bundle adjustment; the remainder are held at
their physically-derived values.

## Interior orientation

The interior orientation describes how a ground ray is mapped onto the focal
plane and is governed by four factors. The **focal length** (`f = 1.52 m`) is
the lens focal length taken directly from the KH-9 sensor specification. The
**pitch** is the physical sample spacing on the focal plane, expressed in metres
per pixel; it is resolution-dependent, taking the value 1.12 × 10⁻⁴ m for the
sub-16 working imagery and 7 × 10⁻⁶ m at full resolution. The **image size**
records the pixel dimensions of the modelled raster, while the **image centre**
(principal point, ICC) locates the intersection of the optical axis with the
focal plane. The principal point is set to the image half-width by `cam_gen` and
is subsequently corrected by a per-tile offset when a tile, rather than the full
mosaic, is being modelled.

## Scan geometry

Because the optical bar physically sweeps the scene rather than exposing it
instantaneously, the model carries terms that couple pixel column to acquisition
time and look direction. The **scan time** is the total duration of a full sweep,
in seconds; it links each image column to a corresponding instant — and hence to
a platform position — along the orbit. Scan time is a physical quantity and is
therefore independent of image resolution, although it is scaled per tile in
proportion to the tile's fractional width. The **forward tilt** expresses the
along-track tilt of the scan plane away from nadir, in radians, and encodes the
fore/aft viewing geometry that distinguishes the forward (F) and aft (A)
cameras; the aft camera takes the negated value. The **scan direction** fixes the
sign of the column-to-time mapping and is held at `right`, as the left-to-right
mode is unsupported in ASP 3.6.0.

## Platform-motion terms

Three factors describe the dynamics of the platform during the sweep and the
associated image-motion correction. The **speed** is the platform velocity
magnitude used in the velocity-aberration term, and the **velocity** is the
corresponding velocity vector in Earth-centred, Earth-fixed (ECEF) coordinates.
The **motion-compensation factor** (MCF) scales the image-motion-compensation
correction applied across the sweep. In this pipeline, speed and MCF are
initialized to zero, which yields stable, well-conditioned `cam_gen` solutions;
non-zero values were found to drive the solution toward degeneracy.

## Exterior orientation

The exterior orientation is the part of the model that bundle adjustment is
intended to refine. It comprises the **camera centre** (`iC`), the position of
the projection centre in ECEF coordinates, and the **camera rotation** (`iR`), a
3 × 3 matrix giving the body-to-world orientation. Both are obtained by running
`cam_gen` against the four refined ground corners of the image (ordered
upper-left, upper-right, lower-right, lower-left) recovered from the `.tfwx`
georeferencing. For the aft camera, the rotation matrix additionally receives a
180° about-axis correction (`iR · Rz(180°)`) to account for the reversed scan
ordering of the aft optics.

## Earth and datum constants

Two further factors parameterize the ray-to-ground intersection and are held
fixed throughout. The **mean Earth radius** (6 371 000 m) defines the spherical
Earth used for intersection, and the **mean surface elevation** provides the
reference elevation offset for that intersection.

## What bundle adjustment adjusts

In summary, the model is initialized by supplying `cam_gen` with the four refined
ground corners derived from the `.tfwx` georeferencing, together with the fixed
interior, scan-geometry and Earth constants taken from the KH-9 documentation.
`cam_gen` solves for the exterior orientation — the camera centre and rotation —
that best reproduces those corners. Bundle adjustment then iteratively refines
this exterior orientation (an **extrinsics-only** adjustment of `iC` and `iR`)
against the image tie points across repeated passes. The interior optical-bar
parameters are deliberately not floated, because allowing the grouped
intrinsics to vary drives the motion-compensation factor toward a degenerate
solution. The single geometric exception is the forward tilt, which is tuned
offline from the post-adjustment y-residuals rather than by ASP, since it is not
an adjustable parameter within the bundle-adjustment formulation.
