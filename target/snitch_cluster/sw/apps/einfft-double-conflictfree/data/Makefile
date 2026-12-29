# Copyright 2025 KU Leuven.
# Not released under license. All rights reserved.
#
# Author: Robin Geens <robin.geens@esat.kuleuven.be>

MK_DIR   := $(dir $(realpath $(lastword $(MAKEFILE_LIST))))
DATA_DIR ?= $(realpath $(MK_DIR))
CURR_DIR ?= $(DATA_DIR)

# APP_NAME selects the sbt output directory and the datagen cache: this app uses the data of einfft-tiled-is-osgemm.
APP_NAME = einfft-tiled-is-osgemm
GENERATOR_CLASS = datagen.DataGeneratorEinfftMlpIsOs

include $(MK_DIR)/../../common-datagen.mk
