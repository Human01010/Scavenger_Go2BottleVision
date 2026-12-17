#!/usr/bin/env python3
"""Check the SO-101 mount and camera geometry offline.

This tool uses the Python standard library and sends no motor commands.

python3 so101_setup.py --height 0.35 --grasp 0.035 --forward 0.20
python3 so101_setup.py --camera 0.25 0 0.06 30 --K 600 600 320 240 --box 290 260 350 340 --distance 0.7 --kind z
python3 so101_setup.py --test

Use meters, degrees, and pixels. All defaults are illustrative.

For the mount check, height is the height of the arm's URDF origin above
the ground. The grasp argument gives the desired tool center point (TCP)
height. Forward is the horizontal distance from the arm origin to the TCP.
The model uses gripper_frame_link. Measure its offset from the actual
grasp center with the intended gripper and bottle.

The position check ignores ground penetration, tool orientation, collisions
with the arm, body, or legs, payload, balance, and grasp stability. Validate
the mount and the full motion separately before using hardware.

For camera conversion, pass the optical center in body coordinates (forward,
left, up) and the downward pitch angle. The model assumes zero yaw and roll.
Use fx fy cx cy for K and x_min y_min x_max y_max for box. Use aligned,
undistorted inputs and a distance measured at the center pixel of the box.
Choose z for optical depth or range for line-of-sight distance. Use the
result for coarse alignment only.
Model source: https://github.com/TheRobotStudio/SO-ARM100/blob/main/Simulation/SO101/so101_new_calib.urdf
"""
import argparse
from math import cos, sin, hypot, isfinite, radians, pi


def box_point(box, distance, kind, K, camera):
    """Return optical and body coordinates without correcting for the grasp offset."""
    x1, y1, x2, y2 = box
    fx, fy, cx, cy = K
    tx, ty, tz, pitch = camera
    if (not all(map(isfinite, (*box, distance, *K, *camera))) or
            min(fx, fy, distance) <= 0 or x2 <= x1 or y2 <= y1 or kind not in ('z', 'range')):
        raise ValueError('Invalid bounding box, distance, depth type, or camera calibration.')
    a = ((x1+x2)/2-cx) / fx
    b = ((y1+y2)/2-cy) / fy
    z = distance if kind == 'z' else distance / hypot(a, b, 1)
    x, y = a*z, b*z
    t = radians(pitch)
    # Map right/down/forward to forward/left/up, then pitch about the left axis.
    return (x, y, z), (tx + z*cos(t) - y*sin(t), ty - x, tz - z*sin(t) - y*cos(t))


# Joint origins, fixed roll/pitch/yaw angles, and joint limits in meters and radians.
# Shoulder pan, shoulder lift, elbow flex, wrist flex, wrist roll.
# Opening the gripper leaves the model's fixed TCP unchanged.
MODEL = (
    ((.0388353,-8.97657e-9,.0624), (3.14159,0,-3.14159), (-1.91986,1.91986)),
    ((-.0303992,-.0182778,-.0542), (-1.5708,-1.5708,0), (-1.74533,1.74533)),
    ((-.11257,-.028,0), (0,0,1.5708), (-1.69,1.69)),
    ((-.1349,.0052,0), (0,0,-1.5708), (-1.65806,1.65806)),
    ((0,-.0611,.0181), (1.5708,.0486795,3.14159), (-2.74385,2.84121)),
)
TCP = (-.0079,-.000218121,-.0981274)


def rz(p, a):
    x, y, z = p
    return cos(a)*x-sin(a)*y, sin(a)*x+cos(a)*y, z


def ry(p, a):
    x, y, z = p
    return cos(a)*x+sin(a)*z, y, -sin(a)*x+cos(a)*z


def rx(p, a):
    x, y, z = p
    return x, cos(a)*y-sin(a)*z, sin(a)*y+cos(a)*z


def parent(p, j, q):
    # Transform from the tip toward the base. Treat URDF residuals below 1e-12 as zero.
    origin, (r, t, y), limits = MODEL[j]
    assert limits[0] <= q <= limits[1]
    a, b, c = rz(ry(rx(rz(p, q), r), t), y)
    return origin[0]+a, origin[1]+b, origin[2]+c


def fk(q):
    p = TCP
    for j in reversed(range(5)):
        p = parent(p, j, q[j])
    return p


def horizontal_bound():
    # Level mount. Add 0.1 mm to cover rounding in the fixed joint rotations.
    # The shoulder lift axis is 116.6 mm high. The upper arm reaches its lowest
    # vertical displacement near a shoulder lift angle of +100 degrees.
    # Bound the drop by summing the last three link lengths, even though the
    # links may be unable to point straight down at the same time.
    q = MODEL[1][2][1]
    upper_arm_z = .11257*cos(q) - .028*sin(q)
    return -( .1166 + upper_arm_z ) + hypot(*MODEL[3][0]) + hypot(*MODEL[4][0]) + hypot(*TCP) + .0001


def values(j, n):
    lo, hi = MODEL[j][2]
    return [lo+(hi-lo)*i/n for i in range(n)] + [hi]


def sample(n=40):
    # Hold shoulder pan and wrist roll at zero. Include both limits of each remaining joint.
    wrist = parent(TCP, 4, 0)
    lift = values(1, n)
    for q3 in values(3, n):
        p3 = parent(wrist, 3, q3)
        for q2 in values(2, n):
            p2 = parent(p3, 2, q2)
            for q1 in lift:
                yield parent(parent(p2, 1, q1), 0, 0)


def report(height, grasp, forward, tilts):
    if not all(isfinite(v) for v in (height, grasp, forward, *tilts)) or min(height, grasp, forward) < 0:
        raise ValueError('Invalid mounting parameters.')
    points = list(sample())
    print('Mount check | Base height %.1f cm, target TCP height %.1f cm, forward distance %.1f cm' %
          (100*height, 100*grasp, 100*forward))
    print('Level mount | Required drop %.1f cm, upper bound %.1f cm. %s' %
          (100*(height-grasp), 100*horizontal_bound(), 'The target exceeds the vertical reach of a level mount.'
           if height-grasp > horizontal_bound() else 'Check tool orientation and the full path before deciding feasibility.'))
    print('Position samples only, with shoulder pan and wrist roll fixed at zero.\n'
          'A small error cannot confirm a grasp. A large error cannot rule out a reachable pose.')
    print('Tilt (deg)    Lowest TCP height    Nearest target error')
    for angle in tilts:
        t = radians(angle)
        target = ry((forward, 0., grasp-height), -t)
        nearest = min(hypot(x-target[0], y, z-target[2]) for x,y,z in points)
        bottom = height+min(z*cos(t)-x*sin(t) for x,y,z in points)
        print(f'{angle:7.1f}           {100*bottom:7.2f} cm             {1000*nearest:7.1f} mm')
    print('Negative height means the model crosses the ground plane.\n'
          'This check ignores jaw opening, contact, torque, and collisions.')


def tests():
    import unittest

    class SetupTest(unittest.TestCase):
        def test_straight(self):
            a,b = box_point((0,0,2,2), .5, 'z', (1,1,1,1), (.1,0.,0.,0.))
            self.assertEqual(a, (0.,0.,.5))
            self.assertEqual(b, (.6,0.,0.))

        def test_side_and_range(self):
            a,b = box_point((3,0,5,2), 5., 'range', (4,4,1,1), (0.,0.,0.,0.))
            self.assertAlmostEqual(hypot(*a), 5.)
            self.assertEqual(b, (4.,-3.,0.))

        def test_pitch(self):
            _,p = box_point((0,0,2,2), 1., 'z', (1,1,1,1), (0.,0.,0.,30.))
            self.assertAlmostEqual(p[2], -.5)

        def test_bad_depth(self):
            with self.assertRaises(ValueError):
                box_point((0,0,2,2), float('nan'), 'z', (1,1,1,1), (0.,0.,0.,0.))

        def test_bound(self):
            self.assertTrue(.227 < horizontal_bound() < .228)
            bottom = min(z for _,_,z in sample(16))
            self.assertTrue(-horizontal_bound() < bottom < -.22)

        def test_zero_in_sample(self):
            self.assertIn(fk((0,0,0,0,0)), set(sample(4)))

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(SetupTest)
    return unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful()


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--height', type=float, default=.35)
    ap.add_argument('--grasp', type=float, default=.035)
    ap.add_argument('--forward', type=float, default=.2)
    ap.add_argument('--tilts', type=float, nargs='+', default=(0, 15, 30, 45))
    ap.add_argument('--camera', type=float, nargs=4)
    ap.add_argument('--K', type=float, nargs=4)
    ap.add_argument('--box', type=float, nargs=4)
    ap.add_argument('--distance', type=float)
    ap.add_argument('--kind', choices=('z','range'))
    ap.add_argument('--test', action='store_true')
    args = ap.parse_args()
    if args.test:
        raise SystemExit(0 if tests() else 1)
    vision = (args.box, args.distance, args.kind, args.K, args.camera)
    if any(arg is not None for arg in vision):
        if not all(arg is not None for arg in vision):
            ap.error('Provide --box, --distance, --kind, --K, and --camera together for point conversion.')
        optical, body = box_point(*vision)
        print('Optical coordinates [m]', optical)
        print('Body coordinates [m]', body)
        print('Coarse alignment only. Verify depth, grasp offset, and target orientation after settling.')
    else:
        report(args.height, args.grasp, args.forward, args.tilts)
