#!/bin/bash
#$ -N PT
#$ -cwd
#$ -o SGE.out
#$ -e SGE.err
#$ -pe smp 8
#$ -q all.q
#$ -l h_rt=24:00:00

module purge
module load openmpi/4.1.6
module load orca/6.0.0

/share/apps/orca/orca_6_0_0/orca geoopt.in > geoopt.out
