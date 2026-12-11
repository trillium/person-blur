cmake_minimum_required(VERSION 3.24)
project(person-blur LANGUAGES C)

# Headers of OBS 32.0, the oldest release the plugin targets: OBS refuses a plugin built for a
# newer libobs than it runs, and 32.0 headers load in every 32.x.
set(OBS_SOURCE_DIR "" CACHE PATH "obs-studio 32.0 source tree, for libobs headers")
# Optional: an OBS.app whose libobs.framework to link against. Without it libobs symbols stay
# undefined and resolve at load time from the running OBS, which has them loaded already.
set(OBS_APP "" CACHE PATH "OBS.app whose libobs.framework to link against")
# Static library built from ../person-blur/capi (cargo build --release -p person-blur-capi).
set(PERSON_BLUR_CAPI_DIR "" CACHE PATH "directory holding libperson_blur_capi.a")

# libobs headers include simde on Arm.
set(SIMDE_DIR "" CACHE PATH "SIMDe source tree (header-only)")

foreach(var OBS_SOURCE_DIR PERSON_BLUR_CAPI_DIR SIMDE_DIR)
  if(NOT ${var})
    message(FATAL_ERROR "${var} is required")
  endif()
endforeach()

set(CMAKE_C_STANDARD 17)
set(CMAKE_OSX_DEPLOYMENT_TARGET 12.0)
set(CMAKE_OSX_ARCHITECTURES arm64)

add_library(person-blur MODULE src/person-blur-filter.c)
target_include_directories(person-blur PRIVATE
  ${OBS_SOURCE_DIR}/libobs
  ${SIMDE_DIR}
  ${CMAKE_CURRENT_SOURCE_DIR}/cmake
  ${CMAKE_CURRENT_SOURCE_DIR}/../person-blur/capi/include)
target_compile_options(person-blur PRIVATE -Wall -Wextra -Wno-unused-parameter)
target_link_directories(person-blur PRIVATE ${PERSON_BLUR_CAPI_DIR})
target_link_libraries(person-blur PRIVATE person_blur_capi iconv)
if(OBS_APP)
  target_link_libraries(person-blur PRIVATE ${OBS_APP}/Contents/Frameworks/libobs.framework/libobs)
else()
  target_link_options(person-blur PRIVATE -Wl,-undefined,dynamic_lookup)
endif()
# OBS has libobs loaded already; the rpath only lets the linker's install name resolve.
set_target_properties(person-blur PROPERTIES
  BUNDLE TRUE
  BUNDLE_EXTENSION plugin
  PREFIX ""
  MACOSX_BUNDLE_INFO_PLIST ${CMAKE_CURRENT_SOURCE_DIR}/cmake/Info.plist.in
  BUILD_RPATH "@executable_path/../Frameworks"
  INSTALL_RPATH "@executable_path/../Frameworks")
set(PLUGIN_VERSION "0.1.0" CACHE STRING "bundle version")
set(MACOSX_BUNDLE_BUNDLE_VERSION ${PLUGIN_VERSION})
set(MACOSX_BUNDLE_SHORT_VERSION_STRING ${PLUGIN_VERSION})

add_custom_command(TARGET person-blur POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E make_directory $<TARGET_BUNDLE_CONTENT_DIR:person-blur>/Resources
  COMMAND ${CMAKE_COMMAND} -E copy_directory ${CMAKE_CURRENT_SOURCE_DIR}/data
          $<TARGET_BUNDLE_CONTENT_DIR:person-blur>/Resources)
