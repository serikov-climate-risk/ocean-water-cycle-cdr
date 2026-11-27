"""Radiative transfer simulation of the imager channels over a calm sea.

Clear-sky brightness temperatures come from PyRTlib (non-scattering, so no rain)
for standard atmospheres whose water vapour is scaled. The sea surface is flat:
Fresnel reflection with the sea water permittivity of Klein and Swift (1977),
without wind roughness or foam. That permittivity model was built for low
frequencies, so absolute values at the higher channels carry an unknown error;
the study is about the sensitivity of each channel to water vapour.

Usage: python -m owcc.forward
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from owcc.download import ROOT

OUT = ROOT / "outputs" / "forward"
INCIDENCE = 53.1  # degrees at the surface, conical imagers
SALINITY = 35.0
CHANNELS = {"19v": (19.35, "v"), "19h": (19.35, "h"), "22v": (22.235, "v"),
            "37v": (37.0, "v"), "37h": (37.0, "h"), "91v": (91.665, "v"),
            "91h": (91.665, "h")}
ATMOSPHERES = ("TROPICAL", "MIDLATITUDE_SUMMER", "MIDLATITUDE_WINTER", "SUBARCTIC_WINTER")
SCALES = (0.5, 0.75, 1.0, 1.25)


def permittivity(frequency_ghz: float, temperature_k: float,
                 salinity: float = SALINITY) -> complex:
    """Relative permittivity of sea water after Klein and Swift (1977)."""
    t, s = temperature_k - 273.15, salinity
    static = 87.134 - 1.949e-1 * t - 1.276e-2 * t ** 2 + 2.491e-4 * t ** 3
    static *= 1 + 1.613e-5 * s * t - 3.656e-3 * s + 3.210e-5 * s ** 2 - 4.232e-7 * s ** 3
    relaxation = 1.768e-11 - 6.086e-13 * t + 1.104e-14 * t ** 2 - 8.111e-17 * t ** 3
    relaxation *= 1 + 2.282e-5 * s * t - 7.638e-4 * s - 7.760e-6 * s ** 2 + 1.105e-8 * s ** 3
    below = 25.0 - t
    beta = (2.0330e-2 + 1.266e-4 * below + 2.464e-6 * below ** 2
            - s * (1.849e-5 - 2.551e-7 * below + 2.551e-8 * below ** 2))
    conductivity = s * (0.182521 - 1.46192e-3 * s + 2.09324e-5 * s ** 2 - 1.28205e-7 * s ** 3)
    conductivity *= np.exp(-below * beta)
    omega = 2 * np.pi * frequency_ghz * 1e9
    high = 4.9
    return complex(high + (static - high) / (1 + 1j * omega * relaxation)
                   - 1j * conductivity / (omega * 8.854e-12))


def emissivity(frequency_ghz: float, temperature_k: float, polarisation: str,
               incidence: float = INCIDENCE) -> float:
    """One minus the Fresnel power reflectivity of a flat surface."""
    eps = permittivity(frequency_ghz, temperature_k)
    angle = np.deg2rad(incidence)
    root = np.sqrt(eps - np.sin(angle) ** 2)
    first = np.cos(angle) * (eps if polarisation == "v" else 1.0)
    return float(1 - abs((first - root) / (first + root)) ** 2)


def atmosphere(name: str):
    """Height, pressure, temperature and relative humidity of a standard atmosphere."""
    from pyrtlib.climatology import AtmosphericProfiles as profiles
    from pyrtlib.utils import mr2rh, ppmv2gkg

    z, p, _, t, gases = profiles.gl_atm(getattr(profiles, name))
    mixing = ppmv2gkg(gases[:, profiles.H2O], profiles.H2O)
    return z, p, t, mr2rh(p, t, mixing)[0] / 100.0


def column_water(z: np.ndarray, t: np.ndarray, p: np.ndarray, rh: np.ndarray) -> float:
    """Water vapour column in kg m-2 from the profile (Magnus saturation pressure)."""
    celsius = t - 273.15
    saturation = 6.112 * np.exp(17.62 * celsius / (243.12 + celsius))  # hPa
    density = rh * saturation * 100.0 / (461.5 * t)  # kg m-3
    height = z * 1000.0
    return float(np.sum(0.5 * (density[1:] + density[:-1]) * np.diff(height)))


def downwelling(z, p, t, rh, frequencies: np.ndarray, incidence: float = INCIDENCE,
                cloud=None) -> np.ndarray:
    """Sky brightness temperature at the surface along the reflected path.

    From the satellite the library adds the surface emission to the atmosphere but
    leaves out the sky radiation that the surface reflects, so it is computed here.
    `cloud` is (base and top heights, liquid water density profile).
    """
    from pyrtlib.tb_spectrum import TbCloudRTE

    model = TbCloudRTE(z, p, t, rh, frequencies, angles=np.array([90.0 - incidence]),
                       from_sat=False, cloudy=cloud is not None)
    model.init_absmdl("R19SD")
    model.satellite = False
    if cloud is not None:
        model.init_cloudy(cloud[0], np.zeros_like(cloud[1]), cloud[1])
    return model.execute()["tbtotal"].to_numpy(dtype=float)


def simulate(z, p, t, rh, channel: str) -> float:
    """Brightness temperature at the satellite over a flat sea, with the reflected sky."""
    from pyrtlib.tb_spectrum import TbCloudRTE

    frequency, polarisation = CHANNELS[channel]
    frequencies = np.array([frequency])
    model = TbCloudRTE(z, p, t, rh, frequencies,
                       angles=np.array([90.0 - INCIDENCE]), from_sat=True)
    model.init_absmdl("R19SD")
    model.satellite = True
    e = emissivity(frequency, float(t[0]), polarisation)
    model.emissivity = e
    upward = model.execute().iloc[0]
    transmission = np.exp(-(upward["tauwet"] + upward["taudry"]))
    sky = downwelling(z, p, t, rh, frequencies)[0]
    return float(upward["tbtotal"] + (1 - e) * transmission * sky)


def main() -> int:
    rows = []
    for name in ATMOSPHERES:
        z, p, t, rh = atmosphere(name)
        for scale in SCALES:
            moist = np.clip(rh * scale, 0.0, 1.0)
            vapour = column_water(z, t, p, moist)
            for channel in CHANNELS:
                rows.append({"atmosphere": name.lower(), "scale": scale,
                             "water_vapour": vapour, "channel": channel,
                             "brightness_temperature": simulate(z, p, t, moist, channel)})
        print(f"simulated {name.lower()}", flush=True)
    table = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "simulations.csv", index=False, float_format="%.5g")
    slopes = [{"atmosphere": name, "channel": channel,
               "kelvin_per_kg_m2": float(np.polyfit(group.water_vapour,
                                                    group.brightness_temperature, 1)[0])}
              for (name, channel), group in table.groupby(["atmosphere", "channel"], sort=False)]
    slopes = pd.DataFrame(slopes)
    slopes.to_csv(OUT / "sensitivity.csv", index=False, float_format="%.4g")
    figure, axes = plt.subplots(2, 4, figsize=(13, 6), sharex=True)
    for axis, channel in zip(axes.ravel(), CHANNELS):
        for name, group in table[table.channel == channel].groupby("atmosphere", sort=False):
            axis.plot(group.water_vapour, group.brightness_temperature, marker="o",
                      markersize=3, label=name.replace("_", " "))
        axis.set_title(channel, fontsize=9)
    axes.ravel()[-1].axis("off")
    axes.ravel()[-1].legend(*axes.ravel()[0].get_legend_handles_labels(), fontsize=8)
    figure.supxlabel("water vapour (kg m$^{-2}$)", fontsize=9)
    figure.supylabel("simulated brightness temperature (K)", fontsize=9)
    figure.tight_layout()
    figure.savefig(OUT / "sensitivity.png", dpi=130)
    plt.close(figure)
    print(slopes.pivot(index="channel", columns="atmosphere",
                       values="kelvin_per_kg_m2").to_string(float_format=lambda v: f"{v:.2f}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
