/* libobs's obs-config.h includes a generated obsconfig.h that only matters to libobs itself;
 * the plugin uses obs_module_file and never reads these paths. */
#pragma once
#define OBS_INSTALL_PREFIX ""
#define OBS_DATA_PATH "data"
#define OBS_PLUGIN_PATH "plugins"
#define OBS_PLUGIN_DESTINATION "plugins"
#define OBS_RELEASE_CANDIDATE 0
#define OBS_BETA 0
