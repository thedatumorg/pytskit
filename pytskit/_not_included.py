"""Models whose implementation is not shipped with pytskit for licensing reasons.

Their classes can still be imported, but creating one raises
:class:`ModelNotIncludedError`. To enable a model again, add an implementation
under a compatible licence and delete its entry from ``NOT_INCLUDED``.
"""

# model name -> (why it is left out, where to find the original or None)
NOT_INCLUDED = {
    "MiniRocket": ("the original code is GPL-3.0", "https://github.com/angus924/minirocket"),
    "MultiRocket": ("the original code is GPL-3.0", "https://github.com/ChangWeiTan/MultiRocket"),
    "Hydra": ("the original code is GPL-3.0", "https://github.com/angus924/hydra"),
    "QUANT": ("the original code is GPL-3.0", "https://github.com/angus924/quant"),
    "WEASEL v2": ("the original code is GPL-3.0", "https://github.com/patrickzib/dictionary"),
    "t-LeNet": ("the original code is GPL-3.0", "https://github.com/hfawaz/dl-4-tsc"),
    "TWIESN": ("the original code is GPL-3.0", "https://github.com/hfawaz/dl-4-tsc"),
    "InceptionTime": ("the original code is GPL-3.0", "https://github.com/hfawaz/InceptionTime"),
    "H-InceptionTime": ("the original code is GPL-3.0", "https://github.com/MSD-IRIMAS/CF-4-TSC"),
    "OmniScaleCNN": ("the version used here is GPL-3.0", "https://github.com/dl4sits/BreizhCrops"),
    "One-Fits-All (GPT4TS)": (
        "the original code has no licence",
        "https://github.com/DAMO-DI-ML/NeurIPS2023-One-Fits-All",
    ),
    "TEST": ("the original code has no clear licence", "https://openreview.net/forum?id=Tuh4nZVb0g"),
    "SimMTM": ("the original code has no licence", "https://github.com/thuml/SimMTM"),
    "ResNet (forecasting)": (
        "the original code has no licence",
        "https://github.com/JayPatwardhan/ResNet-PyTorch",
    ),
    "LDPS": ("the original code has no licence", "https://github.com/rtavenar/LDPS"),
    "SOM-VAE": ("the original code has no licence", "https://github.com/KurochkinAlexey/SOM-VAE"),
    "r-STSF": ("the original code has no licence", "https://github.com/stevcabello/r-STSF"),
    "TSC-RTF": ("the original code has no licence", "https://github.com/Ji-Cun/TSC_RTF"),
    "TiRex": ("the original licence adds extra terms", "https://github.com/NX-AI/tirex"),
    "TabPFN": ("the original licence adds extra terms", "https://github.com/PriorLabs/TabPFN"),
    "LITE": ("the original code is GPL-3.0", "https://github.com/MSD-IRIMAS/LITE"),
    "ResNet (classification)": (
        "the source and licence of the code are not confirmed yet",
        "https://arxiv.org/abs/1611.06455",
    ),
    "TapNet": (
        "the source and licence of the code are not confirmed yet",
        "https://doi.org/10.1609/aaai.v34i04.6165",
    ),
    "MACNN": (
        "the source and licence of the code are not confirmed yet",
        "https://doi.org/10.1016/j.neunet.2021.01.001",
    ),
    "DKN": (
        "the source and licence of the code are not confirmed yet",
        "https://doi.org/10.1109/tsmc.2023.3342640",
    ),
    "VaDE": (
        "the source and licence of the code are not confirmed yet",
        "https://arxiv.org/abs/1611.05148",
    ),
    "DCN": (
        "the source and licence of the code are not confirmed yet",
        "https://arxiv.org/abs/1610.04794",
    ),
    "DEPICT": (
        "the source and licence of the code are not confirmed yet",
        "https://arxiv.org/abs/1704.06327",
    ),
    "DTSCNRV": ("the source and licence of the code are not confirmed yet", None),
    "FCN (clustering)": ("the source and licence of the code are not confirmed yet", None),
    "U-Shapelet": (
        "the source and licence of the code are not confirmed yet",
        "https://doi.org/10.1137/1.9781611974010.101",
    ),
    "Density Peaks": (
        "the source and licence of the code are not confirmed yet",
        "https://doi.org/10.1126/science.1242072",
    ),
    "MSM": (
        "our version was translated from GPL-2.0 code",
        "https://github.com/dotnet54/multivariate-measures",
    ),
    "GAK": (
        "our version was translated from MPL/GPL/LGPL code",
        "https://marcocuturi.net/GA.html",
    ),
    "KDTW": ("the source files say GPL", "https://github.com/pfmarteau/KDTW"),
    "PatchMLP": ("the original code has no licence", "https://github.com/TangPeiwang/PatchMLP"),
}


class ModelNotIncludedError(NotImplementedError):
    """Raised when a model that needs external code is used."""


def require_model(*names):
    """Raise ModelNotIncludedError if any of the named models needs external code that is not shipped."""
    for name in names:
        if name in NOT_INCLUDED:
            reason, url = NOT_INCLUDED[name]
            raise ModelNotIncludedError(
                f"{name} needs external code that pytskit does not ship for licensing reasons: {reason}."
                + (f" Original work: {url}" if url else "")
            )


def placeholder(name):
    """Return a callable that stands in for a missing class or function of a model."""

    def missing(*args, **kwargs):
        require_model(name)
        raise ModelNotIncludedError(f"{name} has no implementation in pytskit.")

    return missing
