# OPM-spinal_forward-models

This repository contains MATLAB code developed as part of an MSc research project investigating brain–spinal cord–muscle connectivity using optically pumped magnetometer (OPM) recordings.

The project extends the work of Spedden et al. on the simultaneous measurement and analysis of brain, spinal cord, and muscle activity using OPMs. The original analysis pipeline and associated data are available in the meaghanspedden/brainspine-connectivity repository. The code provided here builds on this pipeline and uses data and preprocessing outputs generated through the original analysis framework.

The present code was used to implement and compare two approaches to spinal cord forward modelling:

- Biot–Savart (BS) model
- Infinite current dipole (Coil) model 

These forward models were used to generate spinal lead fields for subsequent source reconstruction and spinal cord–muscle coherence analyses.
