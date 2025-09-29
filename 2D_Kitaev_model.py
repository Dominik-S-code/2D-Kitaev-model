import numpy as np
from matplotlib import pyplot as plt
import matplotlib as mpl
from PIL import Image
import io
import time
import os
from os.path import splitext
from typing import Union
from argparse import ArgumentParser
import torch

from Input import Input
from collections.abc import Iterable

from Generators.Initializer import Initializer
from Generators.Initializer_cpu import Initializer_cpu

from Generators.Generator import Generator
from Generators.Generator_cpu import Generator_cpu
from Generators.Generator_torchBatch import Generator_torchBatch
from Generators.Generator_torch import Generator_torch



class Scrambling:
    def __init__(self, initializer: Initializer, generator: Generator):
        self.initializer = initializer
        self.generator = generator

    def generate_image(self, input: Input, t: Union[float, Iterable[float]], filename: str = None):
        """
        Generate an image/batch of images of the scrambling results.
        """
        start = time.time()
        generator_data = self.initializer.initialize(input)
        print ("Initialization complete.", "Time:", time.time() - start, "seconds")
        start = time.time()
        if not isinstance(t, Iterable):
            image = self.generator.generate_frame(generator_data, t)
            print("Image generation complete.", "Time:", time.time() - start, "seconds")
            self._save_image(0, image, filename,t)
        else:
            images = self.generator.generate_batch(generator_data, t)
            print("Batch generation complete.", "Time:", time.time() - start, "seconds")
            os.makedirs(filename, exist_ok=True)
            for i, frame in enumerate(images):
                self._save_image(i, frame, f'{filename}img_{i}',t[i])
    
    def generate_video(self, input: Input, range: tuple[float, float], fps: float, filename: str = None):
        """
        Generate a video of the scrambling results.
        """
        start = time.time()
        generator_data = self.initializer.initialize(input)
        print ("Initialization complete.", "Time:", time.time() - start, "seconds")
        start = time.time()
        t = np.arange(range[0], range[1], range[2])
        images = self.generator.generate_batch(generator_data, t)
        print("Video generation complete.", "Time:", time.time() - start, "seconds")
        self._save_gif(images, fps, filename)

    def calculate_speed(self, input: Input, range: tuple[float, float], accuracy: int = 2):
        """
        Calculate the speed of the perturbation's propagation.
        """
        start = time.time()
        generator_data = self.initializer.initialize(input)
        print ("Initialization complete.", "Time:", time.time() - start, "seconds")
        start = time.time()
        speed = self.generator.calculate_speed(generator_data, range, accuracy)
        print("Speed calculation complete.", "Time:", time.time() - start, "seconds")
        speed = round(speed, 2*accuracy)
        print(f"Speed of perturbation propagation: {speed} sites per time unit")

    def speed_evolution(self, input: Input, range: tuple[float, float], accuracy: int = 2, delta_t: float = 5, no_of_steps: int = 5):
        """
        Calculate the speed of the perturbation's propagation.
        """
        start = time.time()
        generator_data = self.initializer.initialize(input)
        print ("Initialization complete.", "Time:", time.time() - start, "seconds")
        start = time.time()
        speed = self.generator.speed_evolution(generator_data, range, accuracy, delta_t, no_of_steps)
        avg = np.mean(speed[1])
        print("Speed evolution calculation complete.", "Time:", time.time() - start, "seconds")
        plt.plot(speed[0], speed[1], marker='o')
        plt.xlabel('Time')
        plt.ylabel('Speed (sites per time unit)')
        plt.title('Speed of Perturbation Propagation Over Time')
        plt.ylim(0.4, 1)
        plt.axhline(y=avg, color='red', linestyle='--', label=f'Average = {avg:.2f}')
        plt.grid(True)
        plt.savefig(f'./out/speed_evolution_n{input.n}_range{range[0]}_{range[1]}_dt{delta_t}_steps{no_of_steps}.png', dpi=300, bbox_inches='tight')
        plt.close()
        # plt.show()

    def generate_otoc(self, input: Input, t: Union[float, Iterable[float]], filename: str = None):
        """
        Generate an image/batch of images of the scrambling results.
        """
        start = time.time()
        generator_data = self.initializer.initialize(input)
        # boundary_sites = np.arange((input.n - 1)*4, dtype=np.int32)
        print ("Initialization complete.", "Time:", time.time() - start, "seconds")
        start = time.time()
        if not isinstance(t, Iterable):
            otoc, index = self.generator.generate_boundary(generator_data, t)
            print("Image generation complete.", "Time:", time.time() - start, "seconds")
            # self._save_image(0, image, filename,t)
            print(otoc)
        else:
            os.makedirs(filename, exist_ok=True)
            otoc_table = [None] * len(t)
            for i, t_batch in enumerate(t):
                # otoc, index = self.generator.generate_boundary(generator_data, t_batch)
                otoc, index = self.generator.generate_edge(generator_data, t_batch)
                otoc_table[i] = otoc
            boundary_sites = np.arange(len(otoc), dtype=np.int32)
            print("Batch generation complete.", "Time:", time.time() - start, "seconds")
            print("Saving the images...")
            for i, t_batch in enumerate(t):
                # plt.plot(boundary_sites, (otoc_table[i-1]+otoc_table[i]+otoc_table[i+1])/3, marker='o')
                with open(f"{filename}time{t_batch}.dat", "w") as dat:
                    for a, b in zip(boundary_sites, otoc_table[i]):
                        dat.write(f"{a}\t{b}\n")
                plt.plot(boundary_sites, otoc_table[i], marker='o')
                plt.xlabel('Site')
                plt.ylabel('OTOC')
                plt.title(f'Perturbation at the Boundary at time t={t_batch}')
                # plt.axhline(y=avg, color='red', linestyle='--', label=f'Average = {avg:.2f}')
                plt.grid(True)
                plt.ylim(-0.01, 0.15)
                plt.savefig(f'{filename}time{t_batch}.png', dpi=300, bbox_inches='tight')
                plt.close()
            # sum_otoc = [None] * len(t)
            # otoc_diff = [None] * (len(t)-1)
            # sum_otoc_diff = [None] * (len(t)-1)
            # for i, t_batch in enumerate(t):
            #     sum_otoc[i] = (otoc_table[i-1]+otoc_table[i]+otoc_table[i+1])/3
            # for i in range(len(t)-1):
            #     otoc_diff[i] = otoc_table[i+1]-otoc_table[i]
            #     sum_otoc_diff[i] = sum_otoc[i+1]-sum_otoc[i]
            # print(f"Median of OTOC differences between frames: {np.median(otoc_diff)}")
            # print(f"Median of summed OTOC differences between frames: {np.median(sum_otoc_diff)}")

    def generate_positions(self, input: Input, t: Union[float, Iterable[float]], filename: str = None):
        """
        Generate an image/batch of images of the scrambling results.
        """
        start = time.time()
        generator_data = self.initializer.initialize(input)
        print ("Initialization complete.", "Time:", time.time() - start, "seconds")
        start = time.time()
        if not isinstance(t, Iterable):
            j_peak, j_weighted, j_all_weighted, j_wavefront = self.generator.positions(generator_data, t)
            print(f"j_peak: {j_peak}, j_weighted_peak: {j_weighted}, j_weighted_all: {j_all_weighted}, j_wavefront: {j_wavefront}", "Time:", time.time() - start, "seconds")
            with open(f"{filename}.dat", "w") as dat:
                dat.write(f"j_peak: {j_peak}, j_weighted_peak: {j_weighted}, j_weighted_all: {j_all_weighted}, j_wavefront: {j_wavefront}")
        else:
            len_t = len(t)
            j_peak = [None] * len_t
            j_weighted = [None] * len_t
            j_all_weighted = [None] * len_t
            j_wavefront = [None] * len_t
            for i, t_ in enumerate(t):
                j_peak[i], j_weighted[i], j_all_weighted[i], j_wavefront[i] = self.generator.positions(generator_data, t_)
            print("Generation of positions complete.", "Time:", time.time() - start, "seconds")
            plt.plot(t, j_peak, marker='o', label='j_peak', color='mediumblue')
            plt.plot(t, j_weighted, marker='o', label='j_weighted_peak', color='orangered')
            plt.plot(t, j_all_weighted, marker='o', label='j_weighted_all', color='forestgreen')
            plt.plot(t, j_wavefront, marker='o', label='j_wavefront', color='darkslategray')
            plt.legend(['j_peak', 'j_weighted_peak', 'j_weighted_all', 'j_wavefront'], loc='best')
            plt.xlabel('Time')
            plt.ylabel('Position')
            plt.title(f'Positions of chosen points at the boundary over time')
            # plt.axhline(y=avg, color='red', linestyle='--', label=f'Average = {avg:.2f}')
            # plt.grid(True)
            # plt.ylim(-0.01, 0.15)
            plt.savefig(f'{filename}.png', dpi=300, bbox_inches='tight')
            plt.close()
            with open(f"{filename}.dat", "w") as dat:
                for a, b, c, d, e in zip(t, j_peak, j_weighted, j_all_weighted, j_wavefront):
                    dat.write(f"{a}\t{b}\t{c}\t{d}\t{e}\n")


    def _save_gif(self, frames, fps, filename):
        new_frames = []
        cmap = mpl.colors.LinearSegmentedColormap.from_list('my_colormap', ['white', 'blue'], 256)

        for frame in frames:
            fig, ax = plt.subplots()
            ax.imshow(frame, interpolation='nearest', cmap=cmap)
            ax.axis('off')

            buf = io.BytesIO()
            plt.savefig(buf, format='png', dpi=400, bbox_inches='tight')
            buf.seek(0)

            new_frames.append(Image.open(buf))
            plt.close(fig)

        new_frames[0].save(
            f'{filename}.gif',
            save_all=True,
            append_images=new_frames[1:],
            duration=1000/fps,  
            loop=0  
        )
        print("GIF saved as", filename + ".gif")


    def _save_image(self, num, frame, filename,t):
        cmap = mpl.colors.LinearSegmentedColormap.from_list('my_colormap', ['white','blue'], 256)
        plt.imshow(frame, interpolation='nearest', cmap=cmap)
        plt.axis('off')
        plt.text(2,2,f't={t}', fontsize=16)
        plt.savefig(f'{filename}.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("Image saved as", filename + ".png")


def gather_args():
    parser = ArgumentParser(description="Run a numerical simulation for a square atomic lattice calculating scrambling, edge states or electronic density.")
    mode_subparsers = parser.add_subparsers(dest='mode', required=True, help="Mode of operation: 'image', 'video' or 'speed'.")
    image_parser = mode_subparsers.add_parser('image', help="Generate a single image or a series of images.")
    image_parser.add_argument('--system_size', '-n', type=int, help="System size.", default=10)
    image_parser.add_argument('--time', '-t', type=float, help="Time at which to generate the image.", default=5.0)
    image_parser.add_argument('--filename', type=str, help="Filename to save the image to.", default=None)
    image_parser.add_argument('--range', '-r', type=float, nargs=3, help="Range of time: start stop jump.", default=None)

    video_parser = mode_subparsers.add_parser('video', help="Generate a video.")
    video_parser.add_argument('--system_size', '-n', type=int, help="System size.", default=10)
    video_parser.add_argument('--range', '-r', type=float, nargs=3, help="Range of time: start stop jump.", default=(0.0, 10.0, 1.0))
    video_parser.add_argument('--fps', type=float, help="Frames per second of the video.", default=15.0)
    video_parser.add_argument('--filename', type=str, help="Filename to save the video to.", default=None)

    speed_parser = mode_subparsers.add_parser('speed', help="Calculate the average speed of the perturbation's propagation between two points in time.")
    speed_parser.add_argument('--system_size', '-n', type=int, help="System size.", default=10)
    speed_parser.add_argument('--range', '-r', type=float, nargs=2, help="Times between which the speed is measured: start stop.", default=(5.0, 10.0))
    speed_parser.add_argument('--accuracy', '-a', type=int, help="Higher values increase the accuracy of the results and the time of the calculations.", default=2.0)
    speed_parser.add_argument('--evolution', '-e', type=float, nargs=2, help="Changes the calculation to measure the evolution of speed in time. Format: delta_t no_of_steps", default=None)

    otoc_parser = mode_subparsers.add_parser('otoc', help="Calculate the values of the OTOC on the boundary.")
    otoc_parser.add_argument('--system_size', '-n', type=int, help="System size.", default=10)
    otoc_parser.add_argument('--time', '-t', type=float, help="Time at which to generate the image.", default=5.0)
    otoc_parser.add_argument('--range', '-r', type=float, nargs=3, help="Range of time: start stop jump.", default=None)

    pos_parser = mode_subparsers.add_parser('positions', help="Get the positions of the peak, center of mass and the wavefront.")
    pos_parser.add_argument('--system_size', '-n', type=int, help="System size.", default=10)
    pos_parser.add_argument('--time', '-t', type=float, help="Time at which to generate the image.", default=5.0)
    pos_parser.add_argument('--range', '-r', type=float, nargs=3, help="Range of time: start stop jump.", default=None)
    
    parser.add_argument('--generator', '-g', type=str, choices=['cpu', 'torch'], help="Acceleration mode: 'cpu' or 'torch'.", default='torch')
    parser.add_argument('--device', '-d', type=str, help="With torch generator. Device to use (e.g. 'cuda' or 'cpu').", default=None)
    parser.add_argument('--torch_batch', '-b',  action='store_true', help="Use torch batch generator. (Memory heavy)")

    return parser.parse_args()

def get_generator(args):
    if args.generator == 'cpu':
            return Generator_cpu()
    elif args.generator == 'torch':
        device = args.device
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print("Using device:", device)
        if args.torch_batch:
            return Generator_torchBatch(device)
        else:
            return Generator_torch(device)
    else:
        raise ValueError("Invalid generator. Use 'cpu' or 'torch'.")
    
def range_to_text(range):
    range_start, range_end, range_jump = range
    range_start = f"{range_start:.2f}".replace('.', 'p')
    range_end = f"{range_end:.2f}".replace('.', 'p')
    range_jump = f"{range_jump:.2f}".replace('.', 'p')
    return range_start, range_end, range_jump

def get_filename(args):
    if args.filename is None:
        if args.mode == 'image':
            if args.range is not None:
                range_start, range_end, range_jump = range_to_text(args.range)
                return f"./out/batch_n{args.system_size}_range{range_start}_{range_end}_{range_jump}/"
            else:
                t = f"{args.time:.2f}".replace('.', 'p')
                return f"./out/img_n{args.system_size}_t{t}"
        elif args.mode == 'video':
            range_start, range_end, range_jump = range_to_text(args.range)
            return f"./out/vid_n{args.system_size}_range{range_start}_{range_end}_{range_jump}_fps{args.fps}"
        elif args.mode == 'speed':
            return "placeholder"
    else:
        return splitext(args.filename)[0]

    
if __name__ == "__main__":
    args = gather_args()

    input = Input(args.system_size)
    generator = get_generator(args)
    initializer = Initializer_cpu()
    scrambling = Scrambling(initializer, generator)
    # filename = get_filename(args)

    if args.mode == 'image':
        filename = get_filename(args)  
        if args.range is not None:
            range = np.arange(args.range[0], args.range[1], args.range[2])
            print("Range:", range)
            scrambling.generate_image(input, range, filename)
        else:
            scrambling.generate_image(input, args.time, filename)
    elif args.mode == 'video':
        filename = get_filename(args)
        scrambling.generate_video(input, args.range, args.fps, filename)
    elif args.mode == 'speed':
        range = args.range
        accuracy = args.accuracy
        if not isinstance(range, Iterable):
            range = (range, range + 5)
        if accuracy < 1:
            raise ValueError("Accuracy must be at least 1.")
        if args.evolution is not None:
            delta_t, no_of_steps = args.evolution
            print("Calculating speed evolution over time...")
            scrambling.speed_evolution(input, range, accuracy, delta_t, np.int32(no_of_steps))
        else:
            print("Calculating speed of perturbation propagation...")
            scrambling.calculate_speed(input, range, accuracy)
    elif args.mode == 'otoc':
        # filename = get_filename(args) + "_otoc"
        if args.range is not None:
            range_start, range_end, range_jump = range_to_text(args.range)
            filename =  f"./out/otoc_batch_n{args.system_size}_range{range_start}_{range_end}_{range_jump}/"
            range = np.arange(args.range[0], args.range[1], args.range[2])
            print("Range:", range)
            scrambling.generate_otoc(input, range, filename)
        else:
            t = f"{args.time:.2f}".replace('.', 'p')
            filename = f"./out/otoc_n{args.system_size}_t{t}"
            scrambling.generate_otoc(input, args.time, filename)
    elif args.mode == 'positions':
        if args.range is not None:
            range_start, range_end, range_jump = range_to_text(args.range)
            range = np.arange(args.range[0], args.range[1], args.range[2])
            # print("Range:", range)
            filename = f"./out/positions_n{args.system_size}_range{range_start}_{range_end}_{range_jump}"
            scrambling.generate_positions(input, range, filename)
        else:
            filename = f"./out/positions_n{args.system_size}_t{args.time}"
            scrambling.generate_positions(input, args.time, filename)
    else:
        raise ValueError("Invalid mode. Use --help to get the available modes.")

    
        
        
