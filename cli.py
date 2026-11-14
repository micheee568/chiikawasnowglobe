from sys import argv
from os import path
import argparse
import multiprocessing
import numpy as np
from PIL import Image

from ray import render_image
from utils import *

"""
Command line driver for rendering scenes.

When imported this module parses command line arguments, and then when
the render() function is called, it renders and image and writes it to 
the output file.
"""

default_outFile = path.splitext(argv[0])[0] + '.png'

parser = argparse.ArgumentParser(
    description='Render the scene and write it to an image file.',
    epilog='Renders the scene that is built in the scene file.')
parser.add_argument('--nx', type=int, default=256, help='width of output image')
parser.add_argument('--ny', type=int, help='height of output image')
parser.add_argument('--white', type=float, default=1.0, help='white point')
parser.add_argument('--outFile', type=str, default=default_outFile, help='name of output PNG image')
parser.add_argument('--ss', type=int, default=1, help='supersampling grid: render ss*ss sample sets and average them')
parser.add_argument('--procs', type=int, default=1, help='worker processes used to render the sample sets in parallel')
args = parser.parse_args()

_job = None  # set before forking so workers inherit the scene without pickling it

def _render_part(offset):
    return render_image(*_job, offset)

def render(camera, scene, lights, flipY=False):

    ny = args.ny or int(np.round(args.nx / camera.aspect))

    global _job
    _job = (camera, scene, lights, args.nx, ny)
    offsets = [((a + 0.5) / args.ss, (b + 0.5) / args.ss) for a in range(args.ss) for b in range(args.ss)]
    if args.procs > 1:  # fork, not spawn: spawn would re-run the scene script in every worker
        with multiprocessing.get_context('fork').Pool(args.procs) as pool:
            parts = pool.map(_render_part, offsets)
    else:
        parts = [_render_part(o) for o in offsets]
    img = np.mean(parts, axis=0)

    cam_img_ui8 = to_srgb8(img / args.white)
    Image.fromarray(cam_img_ui8, 'RGB').save(args.outFile)
    # Image.fromarray(cam_img_ui8[::-1,:,:], 'RGB').save(args.outFile)
