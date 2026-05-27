from abc import abstractmethod

import torch.nn as nn


class BaseProcess(nn.Module):
    @abstractmethod
    def prepare_inputs(self, **kwargs):
        """Prepare the inputs for the model, including the conditioning.
            (e.g. noise, timesteps, etc)
        Args:
            depends on the model, but usually includes:
                - gt: ground truth data in concatenated format (body, hands, face, etc)
                - data: dictionary of remaining data including conditioning (audio, etc)
        """
        raise NotImplementedError("prepare_inputs is not implemented")
