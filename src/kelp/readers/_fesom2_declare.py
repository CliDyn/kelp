"""What the FESOM2 reader declares."""
from ..core.rotation import FESOM2_ANGLES
from ._declare import EddyVelocityNames, ReaderDeclaration

DECLARATION = ReaderDeclaration(
    var_az=lambda options: None, var_kh=lambda options: None, velocity_terms=True, node_streams=True,
    # the model turns u and v to geographic axes before it writes them, but not this pair
    eddy_velocity=EddyVelocityNames("bolus_u", "bolus_v", "bolus_w", {"fesom2": FESOM2_ANGLES}))
