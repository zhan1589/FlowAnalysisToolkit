from enum import Enum


class SpatialDimension(Enum):
    X = 1
    Y = 2
    Z = 3

    def get_forward(self):
        if self == SpatialDimension.X:
            return SpatialDirection.EAST
        elif self == SpatialDimension.Y:
            return SpatialDirection.NORTH
        elif self == SpatialDimension.Z:
            return SpatialDirection.UPPER
        
    def get_backward(self):
        if self == SpatialDimension.X:
            return SpatialDirection.WEST
        elif self == SpatialDimension.Y:
            return SpatialDirection.SOUTH
        elif self == SpatialDimension.Z:
            return SpatialDirection.LOWER


class SpatialDirection(Enum):
    EAST = 1
    WEST = 2
    NORTH = 3
    SOUTH = 4
    UPPER = 5
    LOWER = 6
