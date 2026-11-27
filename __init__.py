from comfy_api.latest import ComfyExtension, IO
from typing_extensions import override

from .nodes import NODES


class VecShapeExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[IO.ComfyNode]]:
        return NODES


async def comfy_entrypoint() -> VecShapeExtension:
    return VecShapeExtension()
