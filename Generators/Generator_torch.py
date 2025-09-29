import torch
import numpy as np

from .GeneratorData.GeneratorData import GeneratorData
from .GeneratorData.GeneratorData_torch import GeneratorData_torch
from .Generator import Generator


class Generator_torch(Generator):
    """
    Generator class for CPU-based frame generation.
    """

    def __init__(self, device='cuda'):
        self.device = device

    def generate_frame(self, input: GeneratorData, t:float, Vj=None) -> np.ndarray:
        if isinstance(input, GeneratorData_torch):
            pass
        elif isinstance(input, GeneratorData):
            input = GeneratorData_torch.from_generator_data(input, device=self.device)
        else:
            raise ValueError("Input must be of type GeneratorData.")
        One_torch, Vj_torch, Wt_torch, Wt_conj_T_torch = self.make_operators(input, t)
        
        result = np.zeros((input.n, input.n), dtype=np.float32)
        for a in range(input.n):
            for b in range(input.n):
                result[a, b] = self.measure(input, a*input.n + b, One_torch, Vj_torch, Wt_torch, Wt_conj_T_torch)
                percent_done = (a*input.n + b) / (input.n**2) * 100
                print(f'{percent_done:.2f}%', end="\r")
        print("100.00%")
        return result
    
    def generate_batch(self, input: GeneratorData, t_batch:list[float]) -> list[np.ndarray]:
        input = GeneratorData_torch.from_generator_data(input, device=self.device)
        Vj = torch.eye(2*input.n**2, dtype=torch.complex64, device=self.device)
        result = [None] * len(t_batch)
        for i, t in enumerate(t_batch):
            print(f"Generating frame {i+1}/{len(t_batch)}")
            result[i] = self.generate_frame(input, t, Vj)
            
        return result
    
    def calculate_speed(self, input: GeneratorData, range: tuple[float, float], accuracy: int = 2) -> float:
        """
        Calculate the speed of the perturbation's propagation.
        """
        if isinstance(input, GeneratorData_torch):
            pass
        elif isinstance(input, GeneratorData):
            input = GeneratorData_torch.from_generator_data(input, device=self.device)
        else:
            raise ValueError("Input must be of type GeneratorData.")
        
        t_start, t_end = range
        if t_start >= t_end:
            raise ValueError("Start time must be less than end time.")
        
        j_start, OTOC_start = self.find_highest_value(input, t_start)    # Coordinates of the highest value at the start time
        j_end, OTOC_end = self.find_highest_value(input, t_end)        # Coordinates of the highest value at the end time
        # print(f"Start coordinates: {t_start}, {j_start}, OTOC: {OTOC_start}")
        # print(f"End coordinates: {t_end}, {j_end}, OTOC: {OTOC_end}")

        t_start_r = t_start
        t_end_r = t_end

        def j_cheating(j_in, t):
            One, Vj, Wt, Wt_conj_T = self.make_operators(input, t)
            OTOC_values = [self.measure(input, a[1], One, Vj, Wt, Wt_conj_T) for a in j_in]
            js = np.arange(-2, 3)
            j_weighted = np.average(js, weights=OTOC_values) + j_in[2][0]  # Weighted average of the positions
            return j_weighted

        for a in np.arange(1, accuracy, 1):
            t_start = t_start_r
            for b in np.arange(-0.1**(a-1), 0.1**(a-1), 0.1**a):
                One_torch, Vj_torch, Wt_torch, Wt_conj_T_torch = self.make_operators(input, t_start + b)
                OTOC_start_new = self.measure(input, j_start[2][1], One_torch, Vj_torch, Wt_torch, Wt_conj_T_torch)  # OTOC at the start time
                if OTOC_start_new > OTOC_start:
                    OTOC_start = OTOC_start_new
                    t_start_r = t_start + b
                    # print(f"New start time: {t_start_r}")
                # print(f"{t_start + b}, {b}, {j_start}, {OTOC_start_new}, {OTOC_start}")
        j_start_weighted = j_cheating(j_start, t_start_r)
        
        for a in np.arange(1, accuracy, 1):
            t_end = t_end_r
            for b in np.arange(-0.1**(a-1), 0.1**(a-1), 0.1**a):
                One_torch, Vj_torch, Wt_torch, Wt_conj_T_torch = self.make_operators(input, t_end + b)
                OTOC_end_new = self.measure(input, j_end[2][1], One_torch, Vj_torch, Wt_torch, Wt_conj_T_torch)  # OTOC at the end time
                if OTOC_end_new > OTOC_end:
                    OTOC_end = OTOC_end_new
                    t_end_r = t_end + b
                    # print(f"New end time: {t_end_r}")
                # print(f"{t_end + b}, {b}, {j_end}, {OTOC_end_new}, {OTOC_end}")
        j_end_weighted = j_cheating(j_end, t_end_r)

        # Calculate the speed based on the frames generated
        # print(f"j_start: {j_start}, j_end: {j_end}, t_start_r: {t_start_r}, t_end_r: {t_end_r}")
        # speed = (j_end[2][0] - j_start[2][0]) / (t_end_r - t_start_r) 
        if j_end_weighted > j_start_weighted:
            speed = (j_end_weighted - j_start_weighted) / (t_end_r - t_start_r)
        else:
            speed = ((input.n)*4 + (j_end_weighted - j_start_weighted)) / (t_end_r - t_start_r)
        
        return speed
    
    def positions(self, input: GeneratorData, t: float) -> np.ndarray:
        """
        Get the positions of the peak, center of mass and the wavefront.
        """        
        if isinstance(input, GeneratorData_torch):
            pass
        elif isinstance(input, GeneratorData):
            input = GeneratorData_torch.from_generator_data(input, device=self.device)
        else:
            raise ValueError("Input must be of type GeneratorData.")
        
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
    
    def generate_boundary(self, input: GeneratorData, t: float) -> np.ndarray:
        """
        Generate only the boundary of the frame.
        """
        if isinstance(input, GeneratorData_torch):
            pass
        elif isinstance(input, GeneratorData):
            input = GeneratorData_torch.from_generator_data(input, device=self.device)
        else:
            raise ValueError("Input must be of type GeneratorData.")
        
        One_torch, Vj_torch, Wt_torch, Wt_conj_T_torch = self.make_operators(input, t)

        result = np.zeros((input.n - 1)*4, dtype=np.float32)
        index = np.zeros((input.n - 1)*4, dtype=np.float32)
        total = (input.n - 1)*4
        b = 0
        for a in range(0, input.n - 1, 1):
            result[a], index[a] = (self.measure(input, a, One_torch, Vj_torch, Wt_torch, Wt_conj_T_torch), a)
            percent_done = (a + b) / total * 100
            print(f'{percent_done:.2f}%', end="\r")
        b += (input.n - 1)
        for a in range(0, input.n - 1, 1):
            result[a + b], index[a+b] = (self.measure(input, (input.n-1)*(a+1)+a, One_torch, Vj_torch, Wt_torch, Wt_conj_T_torch), (input.n-1)*(a+1)+a)
            percent_done = (a + b) / total * 100
            print(f'{percent_done:.2f}%', end="\r")
        b += (input.n - 1)
        for a in range(0, input.n - 1, 1):
            result[a + b], index[a+b] = (self.measure(input, input.n**2-1-a, One_torch, Vj_torch, Wt_torch, Wt_conj_T_torch), input.n**2-1-a)
            percent_done = (a + b) / total * 100
            print(f'{percent_done:.2f}%', end="\r")
        b += (input.n - 1)
        for a in range(0, input.n - 1, 1):
            result[a + b], index[a+b] = (self.measure(input, (input.n-1-a)*input.n, One_torch, Vj_torch, Wt_torch, Wt_conj_T_torch), (input.n-1-a)*input.n)
            percent_done = (a + b) / total * 100
            print(f'{percent_done:.2f}%', end="\r")
        print("100.00%")
        return result, index
    
    def generate_edge(self, input: GeneratorData, t: float) -> np.ndarray:
        """
        Generate only one egde of the frame (for a periodic system in one direction).
        """
        if isinstance(input, GeneratorData_torch):
            pass
        elif isinstance(input, GeneratorData):
            input = GeneratorData_torch.from_generator_data(input, device=self.device)
        else:
            raise ValueError("Input must be of type GeneratorData.")

        One_torch, Vj_torch, Wt_torch, Wt_conj_T_torch = self.make_operators(input, t)

        result = np.zeros(input.n, dtype=np.float32)
        index = np.zeros(input.n, dtype=np.float32)
        for a in np.arange(0, input.n, 1):
            result[a], index[a] = (self.measure(input, (input.n-1-a)*input.n, One_torch, Vj_torch, Wt_torch, Wt_conj_T_torch), (input.n-1-a)*input.n)
            percent_done = (a) / input.n * 100
            print(f'{percent_done:.2f}%', end="\r")
        print("100.00%")
        return result, index
    
    def measure(self, input, j, One_torch, Vj_torch, Wt_torch, Wt_conj_T_torch) -> np.float32:          # j - site of measurement   # This gives us the actual scrambling results
        Vj_torch[2*j:2*j+2, 2*j:2*j+2] = input.pert
        Fj_torch = torch.linalg.det(One_torch + input.M @ (Wt_conj_T_torch @ Vj_torch.conj().T @ Wt_torch @ Vj_torch - One_torch))
        Cj_torch = 2*(1 - torch.real(Fj_torch))
        Vj_torch[2*j:2*j+2,2*j:2*j+2] = torch.eye(2, dtype=torch.complex64, device=self.device)
        return Cj_torch.cpu()
    
    def make_operators(self, input: GeneratorData, t: float, Vj=None):
        """
        Create the necessary operators for the frame generation.
        """
        n = (input.n**2) * 2
        Vj_torch = Vj
        if Vj_torch is None or not isinstance(Vj_torch, torch.Tensor):
            Vj_torch = torch.eye(n, dtype=torch.complex64, device=self.device)
        U_torch = torch.matrix_exp(1j * input.HK2D * t)
        Wt_torch = U_torch @ input.W @ torch.linalg.inv(U_torch)
        Wt_conj_T_torch = Wt_torch.conj().T
        one_torch = torch.eye(n, dtype=torch.complex64, device=self.device)
        return one_torch, Vj_torch, Wt_torch, Wt_conj_T_torch
    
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