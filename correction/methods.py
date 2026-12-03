"""The correction methods by name; every other module reaches a method only through METHODS."""
from correction import beta, normal

METHODS = {"beta": beta, "normal": normal}
