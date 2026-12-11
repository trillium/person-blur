/* C API of person-blur's mask pipeline: segmentation model, temporal smoothing and the
 * edge-softening mask blur. Pixels are never blurred here; the caller draws. */
#ifndef PERSON_BLUR_H
#define PERSON_BLUR_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct pb_handle pb_handle;

/* Mask levers, with the crate's defaults from pb_default_config. */
typedef struct pb_config {
	uint32_t long_side;       /* model input and mask long side, a multiple of 16, at least 32 */
	uint32_t every_n_frames;  /* run the model on every Nth pushed frame */
	float temporal_alpha;     /* weight of the newest model output, in (0, 1] */
	int32_t edge_softening;   /* non-zero: also produce the edge-softened mask */
	uint32_t edge_radius;     /* mask blur radius in mask pixels, at most 32 */
} pb_config;

pb_config pb_default_config(void);

/* Model input and mask size for a frame of the given size: long_side on the long side, the
 * short side following the aspect ratio rounded to a multiple of 16. */
void pb_model_size(uint32_t frame_width, uint32_t frame_height, uint32_t long_side, uint32_t *width,
		   uint32_t *height);

/* Loads the ONNX model and returns a handle, or NULL with a message in err (NUL-terminated,
 * truncated to err_len). */
pb_handle *pb_create(const pb_config *config, const char *model_path, char *err, size_t err_len);

/* Non-zero when the next frame runs the model and so needs a frame. When it is zero the
 * caller skips preparing a frame and calls pb_skip_frame instead; every displayed frame
 * must be counted by exactly one of pb_push_frame and pb_skip_frame. */
int32_t pb_wants_frame(const pb_handle *handle);

/* Pushes an RGBA frame of the model size (multiples of 16). Runs the model every Nth frame,
 * smooths the mask over time and blurs a copy for edge softening. Returns 0, or -1 with the
 * message in err. The handle serializes pushes, skips and lever changes, so they may come from
 * different threads; they may also overlap pb_read_mask. */
int32_t pb_push_frame(pb_handle *handle, const uint8_t *rgba, uint32_t width, uint32_t height, char *err,
		      size_t err_len);

/* Counts a frame the model does not run on (pb_wants_frame was zero): smooths the last model
 * output again, as the crate does on every frame, and refreshes the mask pair. Returns 0, or
 * -1 with the message in err (also when this frame needed pb_push_frame). */
int32_t pb_skip_frame(pb_handle *handle, char *err, size_t err_len);

/* Changes the levers of a live handle without reloading the model. The change takes effect on
 * the next frame and never waits for a running frame. A new long_side re-runs the model at the
 * new size on the next pushed frame; a new temporal_alpha restarts the running mask. Returns
 * 0, or -1 with the message in err when a lever is out of range. */
int32_t pb_set_config(pb_handle *handle, const pb_config *config, char *err, size_t err_len);

/* Copies the newest mask pair as interleaved floats, width * height * 2 values: the
 * smoothed mask, then the edge-softened mask (equal when softening is off). Returns 0, or -1
 * when no frame has been pushed yet or len is too small. */
int32_t pb_read_mask(const pb_handle *handle, float *out, size_t len, uint32_t *width, uint32_t *height);

void pb_destroy(pb_handle *handle);

#ifdef __cplusplus
}
#endif

#endif
