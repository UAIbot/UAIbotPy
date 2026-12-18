from math import sqrt

import numpy as np
import os

from uaibot.graphics.meshmaterial import MeshMaterial
from uaibot.simobjects.pointcloud import PointCloud

from typing import TYPE_CHECKING

from uaibot.utils._backends import get_holder_backend
from uaibot.utils.types import HTMatrix, Matrix, Vector, MetricObject, Simple
from uaibot.utils import (
    cvt,
    is_a_matrix,
    is_a_number,
    is_a_color,
    is_a_groupable_object,
    is_a_list_vector,
    is_a_metric_object,
    is_a_natural_number,
    is_a_name,
    is_a_obj_sim,
    is_a_pd_matrix,
    is_a_simple_object,
    is_a_vector,
    obj_to_cpp,
    trn,
    register_cpp_type,
    GeometryKind,
)
from typing import Optional, Tuple, List


class Box(Simple):
    """
    A box object.

    Parameters
    ----------
    htm : 4x4 numpy matrix
        The object's configuration
        (default: the same as the current HTM).

    name : string
        The object's name.
        (default: '' (automatic)).

    width : positive float
        The object's width, in meters.
        (default: 1).

    depth : positive float
        The object's depth, in meters.
        (default: 1).

    height : positive float
        The object's height, in meters.
        (default: 1).

    color : string
        The object's color, a HTML - compatible string.
        (default: "red").

    opacity : float between 0 and 1
        The opacity. 1 = fully opaque, and 0 = transparent.

    mesh_material: 'MeshMaterial' object
        The object mesh material. If set to 'None', the default is used.
        (default: None).

    surface_spacing : positive float or None
        Maximum spacing, in meters, of the oriented surface samples used by the
        HNESDF and Beker distances. These sums approximate surface integrals, so
        the spacing should be small compared with their smoothing parameter h.
        If None, no samples are built and those distances are not available.
        (default: None).
    """

    #######################################
    # Attributes
    #######################################

    @property
    def width(self) -> float:
        """The box width, in meters."""
        return self._width

    @property
    def height(self) -> float:
        """The box height, in meters."""
        return self._height

    @property
    def depth(self) -> float:
        """The box depth, in meters."""
        return self._depth

    @property
    def surface_spacing(self) -> Optional[float]:
        """Maximum spacing of the oriented surface samples (HNESDF/Beker), or None."""
        return self._surface_spacing

    @property
    def name(self) -> str:
        """The object name."""
        return self._name

    @property
    def htm(self) -> "HTMatrix":
        """Object pose. A 4x4 homogeneous transformation matrix written is scenario coordinates."""
        return np.matrix(self._htm)

    @property
    def color(self) -> str:
        """Color of the object"""
        return self.mesh_material.color

    @property
    def mesh_material(self) -> "MeshMaterial":
        """Mesh material properties of the object"""
        return self._mesh_material

    @property
    def cpp_obj(self):
        """Used in the c++ interface"""
        self._cpp_obj.htm = self._htm
        return self._cpp_obj

    #######################################
    # Constructor
    #######################################

    def __init__(
        self,
        htm: "HTMatrix" = np.identity(4),
        name: str = "",
        width: float = 1,
        height: float = 1,
        depth: float = 1,
        color: str = "red",
        opacity: float = 1,
        mesh_material: Optional["MeshMaterial"] = None,
        surface_spacing: Optional[float] = None,
    ) -> "Box":

        # Error handling
        if not is_a_matrix(htm, 4, 4):
            raise Exception(
                "The parameter 'htm' should be a 4x4 homogeneous transformation matrix."
            )

        if not is_a_number(width) or width < 0:
            raise Exception("The parameter 'width' should be a positive float.")

        if not is_a_number(height) or height < 0:
            raise Exception("The parameter 'height' should be a positive float.")

        if not is_a_number(depth) or depth < 0:
            raise Exception("The parameter 'depth' should be a positive float.")

        if name == "":
            name = "var_box_id_" + str(id(self))

        if not (is_a_name(name)):
            raise Exception(
                "The parameter 'name' should be a string. Only characters 'a-z', 'A-Z', '0-9' and '_' are allowed. It should not begin with a number."
            )

        if not is_a_color(color):
            raise Exception("The parameter 'color' should be a HTML-compatible color.")

        if not (
            (mesh_material is None)
            or isinstance(mesh_material, MeshMaterial)
        ):
            raise Exception(
                "The parameter 'mesh_material' should be either 'None' or a 'uaibot.MeshMaterial' object."
            )

        if (not is_a_number(opacity)) or opacity < 0 or opacity > 1:
            raise Exception("The parameter 'opacity' should be a float between 0 and 1")

        if surface_spacing is not None and (
            isinstance(surface_spacing, bool) or not is_a_number(surface_spacing)
            or not np.isfinite(surface_spacing) or surface_spacing <= 0
        ):
            raise Exception("The parameter 'surface_spacing' should be None or a positive float.")
            # end error handling

        self._width = width
        self._height = height
        self._depth = depth
        self._htm = np.matrix(htm)
        self._name = name
        self._frames = []
        self._max_time = 0
        self._surface_spacing = None if surface_spacing is None else float(surface_spacing)
        self._surface_cache = None  # filled by uaibot.distance._surface

        if mesh_material is None:
            self._mesh_material = MeshMaterial(color=color, opacity=opacity)
        else:
            self._mesh_material = mesh_material

        # Set initial total configuration
        self.set_ani_frame(self._htm)

        if os.environ["CPP_SO_FOUND"] == "1":
            self._cpp_obj = obj_to_cpp(self)

    #######################################
    # Std. Print
    #######################################

    def __repr__(self):

        string = "Box with name '" + self.name + "': \n\n"
        string += " Width (m): " + str(self.width) + "\n"
        string += " Depth (m): " + str(self.depth) + "\n"
        string += " Height (m): " + str(self.height) + "\n"
        string += " Color: " + str(self.color) + "\n"
        string += " HTM: \n" + str(self.htm) + "\n"

        return string

    #######################################
    # Methods
    #######################################

    def add_ani_frame(self, time: float, htm: Optional["HTMatrix"] = None) -> None:
        """
        Add a single configuration to the object's animation queue.

        Parameters
        ----------
        time: positive float
            The timestamp of the animation frame, in seconds.
        htm : 4x4 numpy matrix
            The object's configuration
            (default: the same as the current HTM).

        Returns
        -------
        None
        """
        if htm is None:
            htm = self._htm

        # Error handling
        if not is_a_matrix(htm, 4, 4):
            raise Exception(
                "The parameter 'htm' should be a 4x4 homogeneous transformation matrix."
            )

        if not is_a_number(time) or time < 0:
            raise Exception("The parameter 'time' should be a positive float.")
        # end error handling

        f = [
            time,
            np.around(htm[0, 0], 4).item(),
            np.around(htm[0, 2], 4).item(),
            np.around(-htm[0, 1], 4).item(),
            np.around(htm[0, 3], 4).item(),
            np.around(htm[1, 0], 4).item(),
            np.around(htm[1, 2], 4).item(),
            np.around(-htm[1, 1], 4).item(),
            np.around(htm[1, 3], 4).item(),
            np.around(htm[2, 0], 4).item(),
            np.around(htm[2, 2], 4).item(),
            np.around(-htm[2, 1], 4).item(),
            np.around(htm[2, 3], 4).item(),
            0,
            0,
            0,
            1,
        ]

        self._htm = htm
        self._frames.append(f)
        self._max_time = max(self._max_time, time)

    def set_ani_frame(self, htm: Optional["HTMatrix"] = None) -> None:
        """
        Reset object's animation queue and add a single configuration to the
        object's animation queue.

        Parameters
        ----------
        htm : 4x4 numpy matrix
            The object's configuration
            (default: the same as the current HTM).

        Returns
        -------
        None
        """

        if htm is None:
            htm = self._htm

        # Error handling
        if not is_a_matrix(htm, 4, 4):
            raise Exception(
                "The parameter 'htm' should be a 4x4 homogeneous transformation matrix."
            )

        # end error handling

        self._frames = []
        self.add_ani_frame(0, htm)
        self._max_time = 0

    def gen_code(self, port):
        """Generate code for injection."""

        string = "\n"
        string += "//BEGIN DECLARATION OF THE BOX '" + self.name + "'\n\n"
        string += self.mesh_material.gen_code(self.name, port=port) + "\n"
        string += (
            "const var_"
            + self.name
            + " = new Box("
            + str(self.width)
            + ","
            + str(self.height)
            + ","
            + str(self.depth)
            + ","
            + str(self._frames)
            + ", material_"
            + self.name
            + ");\n"
        )
        string += "sceneElements.push(var_" + self.name + ");\n"
        string += "//USER INPUT GOES HERE"
        return string

    def copy(self) -> "Box":
        """Return a deep copy of the object, without copying the animation frames."""
        return Box(
            self.htm,
            self.name + "_copy",
            self.width,
            self.height,
            self.depth,
            self.color,
            surface_spacing=self.surface_spacing,
        )

    def aabb(self, mode: str = "auto") -> "Box":
        """
        Compute an AABB (axis-aligned bounding box), considering the current orientation of the object.

        Parameters
        ----------
        mode : string
            'c++' for the c++ implementation, 'python' for the python implementation
            and 'auto' for automatic ('c++' is available, else 'python')
            (default: 'auto')

        Returns
        -------
         aabb: the AABB as a uaibot.Box object
        """

        if (mode == "c++") or (mode == "auto" and os.environ["CPP_SO_FOUND"] == "1"):
            obj_cpp = self.cpp_obj

        if mode == "c++" and os.environ["CPP_SO_FOUND"] == "0":
            raise Exception("c++ mode is set, but .so file was not loaded!")

        if mode == "python" or (mode == "auto" and os.environ["CPP_SO_FOUND"] == "0"):
            p1 = (
                self.width * self.htm[:, 0]
                + self.depth * self.htm[:, 1]
                + self.height * self.htm[:, 2]
            )
            p2 = (
                -self.width * self.htm[:, 0]
                + self.depth * self.htm[:, 1]
                + self.height * self.htm[:, 2]
            )
            p3 = (
                self.width * self.htm[:, 0]
                - self.depth * self.htm[:, 1]
                + self.height * self.htm[:, 2]
            )
            p4 = (
                self.width * self.htm[:, 0]
                + self.depth * self.htm[:, 1]
                - self.height * self.htm[:, 2]
            )

            w = np.max([abs(p1[0, 0]), abs(p2[0, 0]), abs(p3[0, 0]), abs(p4[0, 0])])
            d = np.max([abs(p1[1, 0]), abs(p2[1, 0]), abs(p3[1, 0]), abs(p4[1, 0])])
            h = np.max([abs(p1[2, 0]), abs(p2[2, 0]), abs(p3[2, 0]), abs(p4[2, 0])])

            return Box(
                name="aabb_" + self.name,
                width=w,
                depth=d,
                height=h,
                htm=trn(self.htm[0:3, -1]),
                opacity=0.5,
            )

        else:
            aabb = obj_cpp.get_aabb()
            return Box(
                name="aabb_" + self.name,
                width=aabb.lx,
                depth=aabb.ly,
                height=aabb.lz,
                htm=trn(aabb.p),
                opacity=0.5,
            )

    def to_point_cloud(self, disc: float = 0.025, mode: str = "auto") -> "PointCloud":
        """
        Transform the object into a PointCloud object using the discretization 'delta'.

        Parameters
        ----------

        disc: positive float
            Discretization.
            (default: 0.025)

        mode : string
            'c++' for the c++ implementation, 'python' for the python implementation
            and 'auto' for automatic ('c++' is available, else 'python')
            (default: 'auto')

        Returns
        -------
         pointcloud: the pointcloud object.
        """

        if (mode == "c++") or (mode == "auto" and os.environ["CPP_SO_FOUND"] == "1"):
            obj_cpp = self.cpp_obj

        if mode == "c++" and os.environ["CPP_SO_FOUND"] == "0":
            raise Exception("c++ mode is set, but .so file was not loaded!")

        if mode == "python" or (mode == "auto" and os.environ["CPP_SO_FOUND"] == "0"):
            P = np.matrix(np.zeros((3, 0)))

            T = round(2 * np.pi * self.radius / disc) + 1
            R = round(self.radius / disc) + 1
            H = round(self.height / disc) + 1

            for i in range(T):
                u = (2 * np.pi) * i / (T - 1)
                for j in range(H):
                    v = j / (H - 1)

                    x = self.radius * np.cos(u)
                    y = self.radius * np.sin(u)
                    z = -self.height / 2 + v * self.height
                    P = np.block([P, np.matrix([x, y, z]).transpose()])

            for i in range(R):
                v = self.radius * (i / (R - 1))
                T = round(2 * np.pi * v / disc)
                for j in range(T):
                    u = (2 * np.pi) * j / (T - 1)

                    x = v * np.cos(u)
                    y = v * np.sin(u)
                    z = -self.height / 2
                    P = np.block([P, np.matrix([x, y, z]).transpose()])

                    x = v * np.cos(u)
                    y = v * np.sin(u)
                    z = self.height / 2
                    P = np.block([P, np.matrix([x, y, z]).transpose()])

            for i in range(np.shape(P)[1]):
                P[:, i] = self.htm[0:3, 0:3] * P[:, i] + self.htm[0:3, -1]

            return PointCloud(points=P, color=self.color, size=disc / 2)

        else:
            return PointCloud(
                points=obj_cpp.to_pointcloud(disc).points_gp,
                color=self.color,
                size=disc / 2,
            )


    # Compute the projection of a point into an object
    def projection(
        self, point: Vector, h: float = 0, eps: float = 0, mode: str = "auto"
    ) -> Tuple[np.matrix, float]:
        """
        The projection of a point in the object, that is, the
        closest point in the object to a point 'point'.

        Parameters
        ----------
        point : a 3D vector (3-element list/tuple, (3,1)/(1,3)/(3,)-shaped numpy matrix/numpy array)
            The point for which the projection will be computed.

        h : positive float
            Smoothing parameter (only valid in c++ mode)
            (default: 0).

        eps : positive float
            Smoothing parameter (only valid in c++ mode)
            (default: 0).

        Returns
        -------
         proj_point : 3 x 1 numpy matrix
            The projection of the point 'point' in the object.

         d : positive float
            The distance between the object and 'point'.
        """

        if (mode == "c++") or (mode == "auto" and os.environ["CPP_SO_FOUND"] == "1"):
            obj_cpp = self.cpp_obj

        if (h > 0 or eps > 0) and (
            (mode == "python")
            or ((mode == "auto" and os.environ["CPP_SO_FOUND"] == "0"))
        ):
            raise Exception(
                "In Python mode, smoothing parameters 'h' and 'eps' must be set to 0!"
            )

        if not is_a_number(h) or h < 0:
            raise Exception("The optional parameter 'h' must be a nonnegative number.")

        if not is_a_number(eps) or eps < 0:
            raise Exception(
                "The optional parameter 'eps' must be a nonnegative number."
            )

        if not is_a_vector(point, 3):
            raise Exception("The parameter 'point' should be a 3D vector.")

        if mode == "c++" and os.environ["CPP_SO_FOUND"] == "0":
            raise Exception("c++ mode is set, but .so file was not loaded!")

        # end error handling

        point_cvt = cvt(point)

        if mode == "python" or (mode == "auto" and os.environ["CPP_SO_FOUND"] == "0"):
            tpoint = self._htm[0:3, 0:3].T * (point_cvt - self._htm[0:3, 3])

            if abs(tpoint[0, 0]) < self.width / 2:
                x = tpoint[0, 0]
                dx2 = 0
            else:
                x = self.width / 2 if tpoint[0, 0] > 0 else -self.width / 2
                dx2 = (abs(tpoint[0, 0]) - self.width / 2) ** 2

            if abs(tpoint[1, 0]) < self.depth / 2:
                y = tpoint[1, 0]
                dy2 = 0
            else:
                y = self.depth / 2 if tpoint[1, 0] > 0 else -self.depth / 2
                dy2 = (abs(tpoint[1, 0]) - self.depth / 2) ** 2

            if abs(tpoint[2, 0]) < self.height / 2:
                z = tpoint[2, 0]
                dz2 = 0
            else:
                z = self.height / 2 if tpoint[2, 0] > 0 else -self.height / 2
                dz2 = (abs(tpoint[2, 0]) - self.height / 2) ** 2

            d = sqrt(dx2 + dy2 + dz2)

            return (
                self._htm[0:3, 0:3] * np.matrix([[x], [y], [z]]) + self._htm[0:3, 3],
                d,
            )
        else:
            pr = obj_cpp.projection(cvt(point), h, eps)
            return cvt(pr.proj), pr.dist


    def get_candidate_normals(
        self,
        box2: MetricObject,
        is_conservative: bool = True,
        eps_edge: float = 1e-6,
        mode: str = "auto",
        *,
        device=None,
    ):
        """Return the two sets of face directions and the signed edge directions."""
        backend = get_holder_backend(mode, device)
        if backend is not None:
            return backend.get_candidate_normals(
                obj_to_cpp(self), obj_to_cpp(box2), is_conservative, eps_edge
            )

        import torch
        from uaibot.gpu.geometry import extract_VEF

        _, edges_a, normals_a = extract_VEF(self, device=device)
        _, edges_b, normals_b = extract_VEF(box2, device=normals_a.device)
        edges = torch.cat((edges_a, edges_b))
        directions = edges[:0] if is_conservative else torch.cat((edges, -edges))
        return normals_a, normals_b, directions

    def get_vertices(self, mode: str = "auto", *, device=None):
        """Return the eight box vertices in world coordinates."""
        backend = get_holder_backend(mode, device)
        if backend is not None:
            return backend.get_box_vertices(obj_to_cpp(self))

        from uaibot.gpu.geometry import extract_VEF

        vertices, _, _ = extract_VEF(self, device=device)
        # Use the same vertex order as get_box_vertices.
        return vertices[[7, 3, 1, 5, 6, 2, 0, 4]]

    def _oriented_surface(self):
        """Oriented surface samples in the box frame, for HNESDF and Beker.

        Each face is split into ceil(side / surface_spacing) cells along each
        of its sides, with one sample at every cell center: the face's outward
        normal and the cell area as weight. No sample lies on an edge.
        Returns (points (m,3), normals (m,3), weights (m,), centers (1,3)).
        """
        if self._surface_spacing is None:
            raise TypeError(
                "Box needs surface_spacing to be used with HNESDF/Beker "
                "(e.g. Box(..., surface_spacing=0.02))."
            )
        half = np.array([self.width, self.depth, self.height], dtype=float) / 2
        points, normals, weights = [], [], []
        for axis in range(3):
            tangents = [k for k in range(3) if k != axis]
            counts = np.maximum(1, np.ceil(2 * half[tangents] / self._surface_spacing)).astype(int)
            area = np.prod(2 * half[tangents] / counts)
            grids = [(np.arange(n) + 0.5) * (2 * half[k] / n) - half[k]
                     for k, n in zip(tangents, counts)]
            grid = np.stack(np.meshgrid(*grids, indexing="ij"), -1).reshape(-1, 2)
            for side in (-1.0, 1.0):
                local = np.zeros((len(grid), 3))
                local[:, tangents] = grid
                local[:, axis] = side * half[axis]
                normal = np.zeros(3)
                normal[axis] = side
                points.append(local)
                normals.append(np.tile(normal, (len(grid), 1)))
                weights.append(np.full(len(grid), area))
        return np.concatenate(points), np.concatenate(normals), np.concatenate(weights), np.zeros((1, 3))


register_cpp_type(Box, GeometryKind.BOX)
