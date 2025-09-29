import numpy as np
from scipy.linalg import expm
from .GeneratorData.GeneratorData import GeneratorData

class Generator:
    """
    Interface for generating frames.
    """

    def generate_frame(self, input: GeneratorData, t:float, Vj=None) -> np.ndarray:
        """
        Generate frame based on the provided arguments.
        """
        raise NotImplementedError("Subclasses should implement this method.")
    
    def generate_batch(self, input: GeneratorData, t_batch:list[float]) -> list[np.ndarray]:
        Vj = np.identity(2*input.n**2, dtype=np.complex64)
        result = [None] * len(t_batch)
        for i, t in enumerate(t_batch):
            print(f"Generating frame {i+1}/{len(t_batch)}")
            result[i] = self.generate_frame(input, t, Vj)
            
        return result
    
    def calculate_speed(self, input: GeneratorData, range: tuple[float, float], accuracy: int = 2):
        """
        Calculate the speed of perturbation propagation.
        """
        raise NotImplementedError("Subclasses should implement this method.")
    
    def speed_evolution(self, input: GeneratorData, range: tuple[float, float], accuracy: int = 2, delta_t: float = 5, no_on_steps: int = 5) -> list[np.ndarray]:
        time_stamps = np.zeros(no_on_steps, dtype=np.int32)
        speed = np.zeros(no_on_steps, dtype=np.float32)
        for i in np.arange(no_on_steps):
            t_start = range[0] + i * delta_t
            t_end = range[1] + i * delta_t
            # print(f"Calculating speed for interval {i+1}/{no_on_steps}: {t_start} to {t_end}")
            time_stamps[i] = (t_start + t_end) / 2
            speed[i] = self.calculate_speed(input, (t_start, t_end), accuracy)
            # print(f"Speed for interval {i+1}/{no_on_steps}: {speed}")
        
        return time_stamps, speed
    
    def positions(self, input: GeneratorData, t: float) -> np.ndarray:
        """
        Get the positions of the peak, center of mass and the wavefront.
        """
        raise NotImplementedError("Subclasses should implement this method.")

    # def generate_boundary(self, input: GeneratorData, t: float) -> np.ndarray:
    #     """
    #     Generate only the boundary of the frame.
    #     """
    #     raise NotImplementedError("Subclasses should implement this method.")
    
    # def make_operators(self, input: GeneratorData, t: float):
    #     """
    #     Create the operators needed for the measurements.
    #     """
    #     raise NotImplementedError("Subclasses should implement this method.")