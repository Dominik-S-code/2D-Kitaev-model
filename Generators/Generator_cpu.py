import numpy as np
from scipy.linalg import expm

from .Generator import Generator
from .GeneratorData.GeneratorData import GeneratorData

class Generator_cpu(Generator):
    """
    Generator class for CPU-based frame generation.
    """

    def __init__(self):
        pass

    def generate_frame(self, input: GeneratorData, t:float, Vj=None) -> np.ndarray:
        """
        Generate frame based on the provided arguments.
        """
        One, Vj, Wt, Wt_conj_T = self.make_operators(input, t)
        
        result = np.zeros((input.n, input.n), dtype=np.float32)
        for a in range(input.n):
            for b in range(input.n):
                result[a, b] = self.measure(input, a*input.n + b, One, Vj, Wt, Wt_conj_T)
                percent_done = (a*input.n + b) / (input.n**2) * 100
                print(f'{percent_done:.2f}%', end="\r")
        print("100.00%")
        return result

    def generate_batch(self, input: GeneratorData, t_batch:list[float]) -> list[np.ndarray]:
        return super().generate_batch(input, t_batch)
    
    def generate_boundary(self, input: GeneratorData, t: float) -> np.ndarray:
        """
        Generate only the boundary of the frame.
        """
        One, Vj, Wt, Wt_conj_T = self.make_operators(input, t)

        result = np.zeros((input.n - 1)*4, dtype=np.float32)
        index = np.zeros((input.n - 1)*4, dtype=np.float32)
        total = (input.n - 1)*4
        b = 0
        for a in range(0, input.n - 1, 1):
            result[a], index[a] = (self.measure(input, a, One, Vj, Wt, Wt_conj_T), a)
            percent_done = (a + b) / total * 100
            print(f'{percent_done:.2f}%', end="\r")
        b += (input.n - 1)
        for a in range(0, input.n - 1, 1):
            result[a + b], index[a+b] = (self.measure(input, (input.n-1)*(a+1)+a, One, Vj, Wt, Wt_conj_T), (input.n-1)*(a+1)+a)
            percent_done = (a + b) / total * 100
            print(f'{percent_done:.2f}%', end="\r")
        b += (input.n - 1)
        for a in range(0, input.n - 1, 1):
            result[a + b], index[a+b] = (self.measure(input, input.n**2-1-a, One, Vj, Wt, Wt_conj_T), input.n**2-1-a)
            percent_done = (a + b) / total * 100
            print(f'{percent_done:.2f}%', end="\r")
        b += (input.n - 1)
        for a in range(0, input.n - 1, 1):
            result[a + b], index[a+b] = (self.measure(input, (input.n-1-a)*input.n, One, Vj, Wt, Wt_conj_T), (input.n-1-a)*input.n)
            percent_done = (a + b) / total * 100
            print(f'{percent_done:.2f}%', end="\r")
        print("100.00%")
        return result, index
    
    def generate_edge(self, input: GeneratorData, t: float) -> np.ndarray:
        """
        Generate only one egde of the frame (for a periodic system in one direction).
        """
        One, Vj, Wt, Wt_conj_T = self.make_operators(input, t)

        result = np.zeros(input.n, dtype=np.float32)
        index = np.zeros(input.n, dtype=np.float32)
        for a in np.arange(0, input.n, 1):
            result[a], index[a] = (self.measure(input, (input.n-1-a)*input.n, One, Vj, Wt, Wt_conj_T), (input.n-1-a)*input.n)
            percent_done = (a) / input.n * 100
            print(f'{percent_done:.2f}%', end="\r")
        print("100.00%")
        return result, index
    
    def calculate_speed(self, input: GeneratorData, range: tuple[float, float], accuracy: int = 2) -> float:
        """
        Calculate the speed of the perturbation's propagation.
        """
        t_start, t_end = range
        if t_start >= t_end:
            raise ValueError("Start time must be less than end time.")
        
        j_start, OTOC_start = self.find_highest_value(input, t_start)    # Coordinates of the highest value at the start time
        j_end, OTOC_end = self.find_highest_value(input, t_end)        # Coordinates of the highest value at the end time
        # print(f"Start coordinates: {t_start}, {j_start}, OTOC: {OTOC_start}")
        # print(f"End coordinates: {t_end}, {j_end}, OTOC: {OTOC_end}")

        t_start_r = t_start
        t_end_r = t_end

        def j_interpolate(j_in, t):
            One, Vj, Wt, Wt_conj_T = self.make_operators(input, t)
            OTOC_values = [self.measure(input, a[1], One, Vj, Wt, Wt_conj_T) for a in j_in]
            js = np.arange(-2, 3)
            j_weighted = np.average(js, weights=OTOC_values) + j_in[2][0]  # Weighted average of the positions
            return j_weighted

        # print("For start")
        for a in np.arange(1, accuracy, 1):
            t_start = t_start_r
            for b in np.arange(-0.1**(a-1), 0.1**(a-1), 0.1**a):
                One, Vj, Wt, Wt_conj_T = self.make_operators(input, t_start + b)
                OTOC_start_new = self.measure(input, j_start[1], One, Vj, Wt, Wt_conj_T)  # OTOC at the start time
                if OTOC_start_new > OTOC_start:
                    OTOC_start = OTOC_start_new
                    t_start_r = t_start + b
                    # print(f"New start time: {t_start_r}")
                # print(f"{t_start + b}, {b}, {j_start}, {OTOC_start_new}, {OTOC_start}")
        j_start_weighted = j_interpolate(j_start, t_start_r)
        # print(f"Weighted start position: {j_start_weighted}")

        # print("For end")
        for a in np.arange(1, accuracy, 1):
            t_end = t_end_r
            for b in np.arange(-0.1**(a-1), 0.1**(a-1), 0.1**a):
                One, Vj, Wt, Wt_conj_T = self.make_operators(input, t_end + b)
                OTOC_end_new = self.measure(input, j_end[1], One, Vj, Wt, Wt_conj_T)  # OTOC at the end time
                if OTOC_end_new > OTOC_end:
                    OTOC_end = OTOC_end_new
                    t_end_r = t_end + b
                    # print(f"New end time: {t_end_r}")
                # print(f"{t_end + b}, {b}, {j_end}, {OTOC_end_new}, {OTOC_end}")
        j_end_weighted = j_interpolate(j_end, t_end_r)
        # print(f"Weighted end position: {j_end_weighted}")

        # Calculate the speed based on the frames generated
        # print(f"j_start: {j_start}, j_end: {j_end}, t_start_r: {t_start_r}, t_end_r: {t_end_r}")
        # if j_start[0] > j_end[0]:
        #     speed = (j_end[0] - j_start[0]) / (t_end_r - t_start_r)
        # else:
        #     speed = ((input.n)*4 - (j_end[0] - j_start[0])) / (t_end_r - t_start_r)
        # if j_end_weighted > j_start_weighted:
        speed = ((j_end_weighted - j_start_weighted) % (input.n*4 - 4)) / (t_end_r - t_start_r)     # Modulo to account for periodic boundary conditions (needs fixing)
        # else:
        #     speed = ((input.n)*4 + (j_end_weighted - j_start_weighted)) / (t_end_r - t_start_r)
        
        return speed
    
    def positions(self, input: GeneratorData, t: float) -> np.ndarray:
        """
        Get the positions of the peak, center of mass and the wavefront.
        """        
        One, Vj, Wt, Wt_conj_T = self.make_operators(input, t)
        
        edge, index_table = self.generate_edge(input, t)
        j_peak, OTOC_peak = self.find_highest_value(input, t, (edge, index_table))
        OTOC_values = [self.measure(input, a[1], One, Vj, Wt, Wt_conj_T) for a in j_peak]
        js = np.arange(-2, 3)
        j_weighted = np.average(js, weights=OTOC_values) + j_peak[2][0]  # Weighted average of the positions
        j_all_weighted = np.average(np.arange(len(edge)), weights=edge)

        cutoff = np.mean(edge)
        j_wavefront = j_peak[2][0]
        while True:
            if edge[j_wavefront] < cutoff:
                break
            j_wavefront += 1
        return j_peak[2][0], j_weighted, j_all_weighted, j_wavefront
    
    def find_highest_value(self, input: GeneratorData, t: float, working_area: None) -> tuple[list[tuple[int, int]], np.float32]:
        """
        Find the coordinates of the highest value in the generated frame.
        """
        if working_area is None:
            boundary, index_table = self.generate_boundary(input, t)
        else:
            boundary, index_table = working_area
        # print(boundary)
        index = np.int32(np.argmax(boundary))
        max_value = boundary[index]
        index = [(np.mod(index + a, len(index_table)), np.int32(index_table[np.mod(index + a, len(index_table))])) for a in range(-2, 3)]
        # print(index_table)
        return index, max_value
    
    def make_operators(self, input: GeneratorData, t: float, Vj=None):
        """
        Create the necessary operators for the frame generation.
        """
        if Vj is None:
            Vj = np.identity(2*input.n**2, dtype=np.complex64)
        U = expm(np.complex128(1j) * input.HK2D * t)
        Wt = U @ input.W @ np.linalg.inv(U)
        Wt_conj_T = Wt.conj().T
        One = np.identity(2*input.n**2, dtype=np.complex64)
        return One, Vj, Wt, Wt_conj_T
    
    def measure(self, input: GeneratorData, j, One, Vj, Wt, Wt_conj_T) -> np.float32:          # j - site of measurement   # This gives us the actual scrambling results
        Vj[2*j:2*j+2, 2*j:2*j+2] = input.pert
        Fj = np.linalg.det(One + input.M @ (Wt_conj_T @ Vj.conj().T @ Wt @ Vj - One))
        Cj = 2*(1 - np.real(Fj))
        Vj[2*j:2*j+2,2*j:2*j+2] = np.identity(2, dtype=np.complex64)
        return Cj