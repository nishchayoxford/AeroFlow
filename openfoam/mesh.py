"""Generate Gmsh's one-layer prism input independently of the Cartesian solver."""
import re

import numpy as np


def checked_cells(log):
    counts = re.findall(r'^\s*cells:\s*(\d+)\s*$', log, re.M)
    if (len(counts) != 1 or not 6000 <= int(counts[0]) <= 18000
            or not re.search(r'^Mesh OK\.$', log, re.M) or 'Failed' in log
            or not log.rstrip().endswith('End')
            or not all(re.search(r'Mesh has 2 ' + role + r'.*directions \(1 1 0\)', log)
                       for role in ('geometric', 'solution'))):
        raise ValueError('rejected checkMesh output; inspect log.checkMesh')
    return int(counts[0])


def thickness(x):
    scale = 1.008930411365
    z = scale * x
    y = .6/scale * (.2969*np.sqrt(z) - .126*z - .3516*z**2 + .2843*z**3 - .1015*z**4)
    return np.where((x == 0) | (x == 1), 0., y)


def geometry():
    # Use a dense arc-length lookup, then evaluate the formula at each final vertex.
    x = np.linspace(0, 1, 10001)**2
    s = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(thickness(x))))]
    x = np.interp(np.linspace(0, s[-1], 129), s, x)
    upper = np.column_stack((x, thickness(x)))
    outline = np.vstack((upper, upper[-2:0:-1] * (1, -1)))
    points = [f'Point({i}) = {{{a:.17g}, {b:.17g}, 0}};' for i, (a, b) in enumerate(outline, 5)]
    last = 4 + len(outline)
    return '''Point(1) = {-4,-5,0}; Point(2) = {9,-5,0};
Point(3) = {9,5,0}; Point(4) = {-4,5,0};
Line(1) = {1,2}; Line(2) = {2,3}; Line(3) = {3,4}; Line(4) = {4,1};
Curve Loop(1) = {1:4};
''' + '\n'.join(points) + f'\nlast = {last};\n' + '''
For i In {5:last-1}
    Line(i) = {i,i+1};
EndFor
Line(last) = {last,5};
Curve Loop(2) = {5:last};
Plane Surface(1) = {1,2};
e[] = Extrude {0,0,0.1} { Surface{1}; Layers{1}; Recombine; };
Physical Surface("frontBack") = {1,e[0]};
Physical Surface("farfield") = {e[2],e[4],e[5]};
Physical Surface("east") = {e[3]};
Physical Surface("foil") = {e[{6:last+1}]};
Physical Volume("fluid") = {e[1]};
Mesh.Algorithm = 6;
Mesh.MeshSizeExtendFromBoundary = 0;
Mesh.MeshSizeFromPoints = 0;
Mesh.MeshSizeFromCurvature = 0;
Mesh.MeshSizeMax = 0.5;
Field[1] = Distance;
Field[1].PointsList = {5:last};
Field[2] = MathEval;
Field[2].F = "0.0085 + 0.18*F1";
Field[3] = MathEval;
Field[3].F = "0.025 + 0.19*Sqrt((x-Max(1,Min(x,2.5)))^2+(y-0.15*(x-1))^2)";
Field[4] = Min;
Field[4].FieldsList = {2,3};
Background Field = 4;
'''


if __name__ == '__main__':
    print(geometry(), end='')
