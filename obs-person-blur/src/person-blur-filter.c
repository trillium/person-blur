/* OBS video filter "Person Blur": keeps the speaker sharp and blurs the rest.
 *
 * The frame is rendered into a texture, area-averaged to the model's input size on the GPU,
 * and only that small texture is read back. The person-blur Rust library runs the model and
 * returns the smoothed and edge-softened mask; the blur and composite are OBS effects that
 * port person-blur's blur.wgsl and composite.wgsl. */

#include <math.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

#include <obs-module.h>
#include <graphics/graphics.h>
#include <graphics/vec2.h>
#include <graphics/vec4.h>

#include "person_blur.h"

OBS_DECLARE_MODULE()
OBS_MODULE_USE_DEFAULT_LOCALE("person-blur", "en-US")

#define S_TIMING "mask_timing"
#define S_DEBUG "debug_view"
#define S_LONG_SIDE "long_side"
#define S_EVERY_N "every_n_frames"
#define S_ALPHA "temporal_alpha"
#define S_SCALE "blur_scale"
#define S_KERNEL "kernel"
#define S_RADIUS "radius"
#define S_PASSES "passes"
#define S_STEP "person_step"
#define S_SOFTENING "edge_softening"
#define S_EDGE_RADIUS "edge_radius"

enum { TIMING_SAME_FRAME, TIMING_PREVIOUS_FRAME };
enum { DEBUG_OFF, DEBUG_OVERLAY, DEBUG_MASK };
enum { KERNEL_BOX, KERNEL_GAUSSIAN };

/* person-blur's mask.rs DEBUG_TINT, DEBUG_TINT_STRENGTH and RENORM_EPSILON. */
static const float DEBUG_TINT[3] = {0.1f, 0.95f, 0.35f};
static const float DEBUG_TINT_STRENGTH = 0.5f;
static const float RENORM_EPSILON = 1.0f / 255.0f;

struct filter {
	obs_source_t *context;

	/* Settings: libobs runs update and render on the graphics thread, so no lock is needed. */
	int timing, debug, scale, kernel, radius, passes, edge_softening, long_side;
	float person_step;

	gs_effect_t *downscale_fx, *blur_fx, *composite_fx;
	gs_texrender_t *frame_rt, *small_rt, *blur_a, *blur_b;
	gs_stagesurf_t *stage;
	gs_texture_t *mask_tex;
	uint32_t mask_w, mask_h;
	float *mask_buf;
	uint8_t *small_buf;
	size_t small_buf_len;

	/* One render per video frame: a source drawn twice in a frame (studio mode, multiview,
	 * a projector) redraws only the composite from these. */
	bool rendered;
	gs_texture_t *cached_blur;
	uint32_t cached_w, cached_h;

	/* The handle lives from create to destroy; levers change in place with pb_set_config. */
	pb_handle *pb;
	bool model_failed;

	pthread_t worker;
	bool worker_running;
	pthread_mutex_t worker_lock;
	pthread_cond_t worker_cond;
	bool worker_stop, worker_has_job, job_skip;
	uint8_t *job_buf;
	uint32_t job_w, job_h;
	size_t job_cap;
};

#define MASK_MAX_LONG_SIDE 512

static const char *filter_name(void *unused)
{
	UNUSED_PARAMETER(unused);
	return obs_module_text("PersonBlur");
}

static void set_defaults(obs_data_t *s)
{
	pb_config d = pb_default_config();
	obs_data_set_default_int(s, S_TIMING, TIMING_SAME_FRAME);
	obs_data_set_default_int(s, S_DEBUG, DEBUG_OFF);
	obs_data_set_default_int(s, S_LONG_SIDE, d.long_side);
	obs_data_set_default_int(s, S_EVERY_N, d.every_n_frames);
	obs_data_set_default_double(s, S_ALPHA, d.temporal_alpha);
	/* The crate's BlurConfig::default(). */
	obs_data_set_default_int(s, S_SCALE, 2);
	obs_data_set_default_int(s, S_KERNEL, KERNEL_GAUSSIAN);
	obs_data_set_default_int(s, S_RADIUS, 8);
	obs_data_set_default_int(s, S_PASSES, 1);
	obs_data_set_default_double(s, S_STEP, 0.25);
	obs_data_set_default_bool(s, S_SOFTENING, d.edge_softening != 0);
	obs_data_set_default_int(s, S_EDGE_RADIUS, d.edge_radius);
}

static obs_properties_t *get_properties(void *data)
{
	struct filter *f = data;
	obs_properties_t *p = obs_properties_create();
	obs_property_t *l;

	if (f && f->model_failed) {
		obs_property_t *w = obs_properties_add_text(p, "model_missing", obs_module_text("PersonBlur.ModelMissing"),
							    OBS_TEXT_INFO);
		obs_property_text_set_info_type(w, OBS_TEXT_INFO_WARNING);
	}

	l = obs_properties_add_list(p, S_TIMING, obs_module_text("PersonBlur.MaskTiming"), OBS_COMBO_TYPE_LIST,
				    OBS_COMBO_FORMAT_INT);
	obs_property_list_add_int(l, obs_module_text("PersonBlur.MaskTiming.SameFrame"), TIMING_SAME_FRAME);
	obs_property_list_add_int(l, obs_module_text("PersonBlur.MaskTiming.PreviousFrame"), TIMING_PREVIOUS_FRAME);

	l = obs_properties_add_list(p, S_DEBUG, obs_module_text("PersonBlur.DebugView"), OBS_COMBO_TYPE_LIST,
				    OBS_COMBO_FORMAT_INT);
	obs_property_list_add_int(l, obs_module_text("PersonBlur.DebugView.Off"), DEBUG_OFF);
	obs_property_list_add_int(l, obs_module_text("PersonBlur.DebugView.Overlay"), DEBUG_OVERLAY);
	obs_property_list_add_int(l, obs_module_text("PersonBlur.DebugView.Mask"), DEBUG_MASK);

	obs_properties_add_int_slider(p, S_LONG_SIDE, obs_module_text("PersonBlur.MaskSize"), 32, 512, 16);
	obs_properties_add_int_slider(p, S_EVERY_N, obs_module_text("PersonBlur.EveryNFrames"), 1, 30, 1);
	obs_properties_add_float_slider(p, S_ALPHA, obs_module_text("PersonBlur.TemporalAlpha"), 0.05, 1.0, 0.05);

	l = obs_properties_add_list(p, S_SCALE, obs_module_text("PersonBlur.BlurScale"), OBS_COMBO_TYPE_LIST,
				    OBS_COMBO_FORMAT_INT);
	obs_property_list_add_int(l, obs_module_text("PersonBlur.BlurScale.Full"), 1);
	obs_property_list_add_int(l, obs_module_text("PersonBlur.BlurScale.Half"), 2);
	obs_property_list_add_int(l, obs_module_text("PersonBlur.BlurScale.Quarter"), 4);

	l = obs_properties_add_list(p, S_KERNEL, obs_module_text("PersonBlur.Kernel"), OBS_COMBO_TYPE_LIST,
				    OBS_COMBO_FORMAT_INT);
	obs_property_list_add_int(l, obs_module_text("PersonBlur.Kernel.Box"), KERNEL_BOX);
	obs_property_list_add_int(l, obs_module_text("PersonBlur.Kernel.Gaussian"), KERNEL_GAUSSIAN);

	obs_properties_add_int_slider(p, S_RADIUS, obs_module_text("PersonBlur.Radius"), 1, 32, 1);
	obs_properties_add_int_slider(p, S_PASSES, obs_module_text("PersonBlur.Passes"), 1, 4, 1);
	obs_properties_add_float_slider(p, S_STEP, obs_module_text("PersonBlur.PersonStep"), 0.05, 1.0, 0.05);
	obs_properties_add_bool(p, S_SOFTENING, obs_module_text("PersonBlur.EdgeSoftening"));
	obs_properties_add_int_slider(p, S_EDGE_RADIUS, obs_module_text("PersonBlur.EdgeRadius"), 0, 32, 1);
	return p;
}

static char *model_path(void)
{
	return obs_module_file("models/selfie_segmentation_landscape.onnx");
}

static void *worker_main(void *data)
{
	struct filter *f = data;
	char err[256];
	pthread_mutex_lock(&f->worker_lock);
	for (;;) {
		while (!f->worker_has_job && !f->worker_stop)
			pthread_cond_wait(&f->worker_cond, &f->worker_lock);
		if (f->worker_stop)
			break;
		pthread_mutex_unlock(&f->worker_lock);
		int rc = f->job_skip ? pb_skip_frame(f->pb, err, sizeof(err))
				     : pb_push_frame(f->pb, f->job_buf, f->job_w, f->job_h, err, sizeof(err));
		if (rc != 0)
			blog(LOG_WARNING, "[person-blur] mask failed: %s", err);
		pthread_mutex_lock(&f->worker_lock);
		f->worker_has_job = false;
	}
	pthread_mutex_unlock(&f->worker_lock);
	return NULL;
}

static void worker_stop(struct filter *f)
{
	if (!f->worker_running)
		return;
	pthread_mutex_lock(&f->worker_lock);
	f->worker_stop = true;
	pthread_cond_signal(&f->worker_cond);
	pthread_mutex_unlock(&f->worker_lock);
	pthread_join(f->worker, NULL);
	f->worker_running = false;
}

static pb_config read_pb_config(obs_data_t *s)
{
	/* OBS's int slider hands over every integer while it is dragged; the model needs a
	 * multiple of 16 and at least 32. */
	int64_t side = (obs_data_get_int(s, S_LONG_SIDE) + 8) / 16 * 16;
	if (side < 32)
		side = 32;
	if (side > MASK_MAX_LONG_SIDE)
		side = MASK_MAX_LONG_SIDE;
	pb_config cfg = {
		.long_side = (uint32_t)side,
		.every_n_frames = (uint32_t)obs_data_get_int(s, S_EVERY_N),
		.temporal_alpha = (float)obs_data_get_double(s, S_ALPHA),
		.edge_softening = obs_data_get_bool(s, S_SOFTENING),
		.edge_radius = (uint32_t)obs_data_get_int(s, S_EDGE_RADIUS),
	};
	return cfg;
}

static void filter_update(void *data, obs_data_t *s)
{
	struct filter *f = data;
	pb_config cfg = read_pb_config(s);

	f->timing = (int)obs_data_get_int(s, S_TIMING);
	f->debug = (int)obs_data_get_int(s, S_DEBUG);
	f->scale = (int)obs_data_get_int(s, S_SCALE);
	f->kernel = (int)obs_data_get_int(s, S_KERNEL);
	f->radius = (int)obs_data_get_int(s, S_RADIUS);
	f->passes = (int)obs_data_get_int(s, S_PASSES);
	f->person_step = (float)obs_data_get_double(s, S_STEP);
	f->edge_softening = cfg.edge_softening;
	f->long_side = (int)cfg.long_side;

	/* Update runs on the graphics thread: the levers go to the live handle, which applies them
	 * on its next frame without reloading the model or waiting for a running frame. */
	char err[256];
	if (f->pb && pb_set_config(f->pb, &cfg, err, sizeof(err)) != 0)
		blog(LOG_WARNING, "[person-blur] setting refused: %s", err);
}

static void *filter_create(obs_data_t *settings, obs_source_t *source)
{
	struct filter *f = bzalloc(sizeof(*f));
	f->context = source;
	pthread_mutex_init(&f->worker_lock, NULL);
	pthread_cond_init(&f->worker_cond, NULL);
	f->mask_buf = bmalloc((size_t)MASK_MAX_LONG_SIDE * MASK_MAX_LONG_SIDE * 2 * sizeof(float));

	obs_enter_graphics();
	const char *names[3] = {"effects/downscale.effect", "effects/blur.effect", "effects/composite.effect"};
	gs_effect_t **slots[3] = {&f->downscale_fx, &f->blur_fx, &f->composite_fx};
	for (int i = 0; i < 3; i++) {
		char *path = obs_module_file(names[i]);
		char *err = NULL;
		*slots[i] = path ? gs_effect_create_from_file(path, &err) : NULL;
		if (!*slots[i])
			blog(LOG_ERROR, "[person-blur] cannot load %s: %s", names[i], err ? err : "file not found");
		bfree(err);
		bfree(path);
	}
	f->frame_rt = gs_texrender_create(GS_RGBA, GS_ZS_NONE);
	f->small_rt = gs_texrender_create(GS_RGBA_UNORM, GS_ZS_NONE);
	f->blur_a = gs_texrender_create(GS_RGBA16F, GS_ZS_NONE);
	f->blur_b = gs_texrender_create(GS_RGBA16F, GS_ZS_NONE);
	obs_leave_graphics();

	pb_config cfg = read_pb_config(settings);
	char err[512] = "";
	char *path = model_path();
	f->pb = path ? pb_create(&cfg, path, err, sizeof(err)) : NULL;
	if (f->pb)
		blog(LOG_INFO, "[person-blur] mask pipeline ready, model %s", path);
	else
		blog(LOG_ERROR, "[person-blur] cannot start the mask pipeline: %s", path ? err : "model file not found");
	bfree(path);
	f->model_failed = f->pb == NULL;
	if (f->pb) {
		f->worker_stop = false;
		f->worker_running = pthread_create(&f->worker, NULL, worker_main, f) == 0;
	}

	filter_update(f, settings);
	return f;
}

static void filter_destroy(void *data)
{
	struct filter *f = data;
	worker_stop(f);
	if (f->pb)
		pb_destroy(f->pb);
	obs_enter_graphics();
	gs_effect_destroy(f->downscale_fx);
	gs_effect_destroy(f->blur_fx);
	gs_effect_destroy(f->composite_fx);
	gs_texrender_destroy(f->frame_rt);
	gs_texrender_destroy(f->small_rt);
	gs_texrender_destroy(f->blur_a);
	gs_texrender_destroy(f->blur_b);
	gs_stagesurface_destroy(f->stage);
	gs_texture_destroy(f->mask_tex);
	obs_leave_graphics();
	bfree(f->mask_buf);
	bfree(f->small_buf);
	bfree(f->job_buf);
	pthread_mutex_destroy(&f->worker_lock);
	pthread_cond_destroy(&f->worker_cond);
	bfree(f);
}

static void filter_tick(void *data, float seconds)
{
	UNUSED_PARAMETER(seconds);
	struct filter *f = data;
	f->rendered = false;
}

static void set_float2(gs_effect_t *fx, const char *name, float x, float y)
{
	struct vec2 v = {{{x, y}}};
	gs_effect_set_vec2(gs_effect_get_param_by_name(fx, name), &v);
}

static void set_int(gs_effect_t *fx, const char *name, int v)
{
	gs_effect_set_int(gs_effect_get_param_by_name(fx, name), v);
}

static void set_float(gs_effect_t *fx, const char *name, float v)
{
	gs_effect_set_float(gs_effect_get_param_by_name(fx, name), v);
}

static void set_tex(gs_effect_t *fx, const char *name, gs_texture_t *t)
{
	gs_effect_set_texture(gs_effect_get_param_by_name(fx, name), t);
}

/* Runs one pass of `tech` on `fx` into `rt` at width x height; the caller has set the
 * effect's parameters. Returns the render target's texture. */
static gs_texture_t *draw_pass(gs_texrender_t *rt, gs_effect_t *fx, const char *tech, uint32_t w, uint32_t h)
{
	gs_texrender_reset(rt);
	if (!gs_texrender_begin(rt, w, h))
		return NULL;
	struct vec4 clear;
	vec4_zero(&clear);
	gs_clear(GS_CLEAR_COLOR, &clear, 0.0f, 0);
	gs_ortho(0.0f, (float)w, 0.0f, (float)h, -100.0f, 100.0f);
	while (gs_effect_loop(fx, tech))
		gs_draw_sprite(NULL, 0, w, h);
	gs_texrender_end(rt);
	return gs_texrender_get_texture(rt);
}

static bool render_target_to(struct filter *f, uint32_t w, uint32_t h)
{
	obs_source_t *target = obs_filter_get_target(f->context);
	obs_source_t *parent = obs_filter_get_parent(f->context);
	uint32_t parent_flags = obs_source_get_output_flags(parent);

	gs_texrender_reset(f->frame_rt);
	if (!gs_texrender_begin_with_color_space(f->frame_rt, w, h, GS_CS_SRGB))
		return false;
	gs_blend_state_push();
	gs_blend_function_separate(GS_BLEND_SRCALPHA, GS_BLEND_INVSRCALPHA, GS_BLEND_ONE, GS_BLEND_INVSRCALPHA);
	struct vec4 clear;
	vec4_zero(&clear);
	gs_clear(GS_CLEAR_COLOR, &clear, 0.0f, 0);
	gs_ortho(0.0f, (float)w, 0.0f, (float)h, -100.0f, 100.0f);
	/* Mirrors obs_source_process_filter_begin: a plain parent renders by default. */
	if (target == parent && !(parent_flags & OBS_SOURCE_CUSTOM_DRAW) && !(parent_flags & OBS_SOURCE_ASYNC))
		obs_source_default_render(target);
	else
		obs_source_video_render(target);
	gs_blend_state_pop();
	gs_texrender_end(f->frame_rt);
	return true;
}

/* Hands the worker a frame, or a skip, unless it is still busy: that frame is then not counted. */
static void queue_job(struct filter *f, bool skip, const uint8_t *frame, size_t bytes, uint32_t w, uint32_t h)
{
	pthread_mutex_lock(&f->worker_lock);
	if (f->worker_running && !f->worker_has_job) {
		if (!skip) {
			if (f->job_cap < bytes) {
				f->job_buf = brealloc(f->job_buf, bytes);
				f->job_cap = bytes;
			}
			memcpy(f->job_buf, frame, bytes);
			f->job_w = w;
			f->job_h = h;
		}
		f->job_skip = skip;
		f->worker_has_job = true;
		pthread_cond_signal(&f->worker_cond);
	}
	pthread_mutex_unlock(&f->worker_lock);
}

/* Counts a frame the model does not run on, here or on the worker. */
static void skip_model(struct filter *f, int timing)
{
	char err[256];
	if (timing == TIMING_SAME_FRAME) {
		if (pb_skip_frame(f->pb, err, sizeof(err)) != 0)
			blog(LOG_WARNING, "[person-blur] mask failed: %s", err);
		return;
	}
	queue_job(f, true, NULL, 0, 0, 0);
}

/* Reads the small texture back and gives the model its frame: on this thread, or to the worker. */
static void feed_model(struct filter *f, int timing, gs_texture_t *small, uint32_t mw, uint32_t mh)
{
	if (!f->stage || gs_stagesurface_get_width(f->stage) != mw || gs_stagesurface_get_height(f->stage) != mh) {
		gs_stagesurface_destroy(f->stage);
		f->stage = gs_stagesurface_create(mw, mh, GS_RGBA_UNORM);
	}
	gs_stage_texture(f->stage, small);
	uint8_t *src;
	uint32_t linesize;
	if (!gs_stagesurface_map(f->stage, &src, &linesize))
		return;
	size_t row = (size_t)mw * 4, need = row * mh;
	if (f->small_buf_len < need) {
		f->small_buf = brealloc(f->small_buf, need);
		f->small_buf_len = need;
	}
	for (uint32_t y = 0; y < mh; y++)
		memcpy(f->small_buf + y * row, src + (size_t)y * linesize, row);
	gs_stagesurface_unmap(f->stage);

	char err[256];
	if (timing == TIMING_SAME_FRAME) {
		if (pb_push_frame(f->pb, f->small_buf, mw, mh, err, sizeof(err)) != 0)
			blog(LOG_WARNING, "[person-blur] mask failed: %s", err);
		return;
	}
	queue_job(f, false, f->small_buf, need, mw, mh);
}

static bool upload_mask(struct filter *f)
{
	uint32_t w = 0, h = 0;
	if (pb_read_mask(f->pb, f->mask_buf, (size_t)MASK_MAX_LONG_SIDE * MASK_MAX_LONG_SIDE * 2, &w, &h) != 0)
		return false;
	if (!f->mask_tex || w != f->mask_w || h != f->mask_h) {
		gs_texture_destroy(f->mask_tex);
		f->mask_tex = gs_texture_create(w, h, GS_RG32F, 1, NULL, GS_DYNAMIC);
		f->mask_w = w;
		f->mask_h = h;
	}
	uint8_t *dst;
	uint32_t linesize;
	if (!f->mask_tex || !gs_texture_map(f->mask_tex, &dst, &linesize))
		return false;
	for (uint32_t y = 0; y < h; y++)
		memcpy(dst + (size_t)y * linesize, f->mask_buf + (size_t)y * w * 2, (size_t)w * 2 * sizeof(float));
	gs_texture_unmap(f->mask_tex);
	return true;
}

static void blur_weights(int kernel, int radius, float *weight_mul, float *exp_scale)
{
	if (kernel == KERNEL_BOX) {
		*weight_mul = 1.0f / (float)(2 * radius + 1);
		*exp_scale = 0.0f;
		return;
	}
	/* mask.rs kernel_weights: sigma = radius / 2, floored at 0.5. */
	float sigma = fmaxf((float)radius / 2.0f, 0.5f);
	*exp_scale = 1.0f / (2.0f * sigma * sigma);
	float sum = 0.0f;
	for (int k = -radius; k <= radius; k++)
		sum += expf(-(float)(k * k) * *exp_scale);
	*weight_mul = 1.0f / sum;
}

struct blur_params {
	gs_texture_t *mask;
	float texel_x, texel_y;
	int radius;
	float person_step, weight_mul, exp_scale;
};

/* Effect values are cleared after every draw loop, so each pass sets all of them again. */
static gs_texture_t *blur_pass(struct filter *f, const struct blur_params *bp, const char *tech, gs_texture_t *image,
			       float dir_x, float dir_y, gs_texrender_t *rt, uint32_t bw, uint32_t bh)
{
	gs_effect_t *fx = f->blur_fx;
	set_tex(fx, "image", image);
	set_tex(fx, "mask_tex", bp->mask);
	set_float2(fx, "dir", dir_x, dir_y);
	set_float2(fx, "texel", bp->texel_x, bp->texel_y);
	set_int(fx, "radius", bp->radius);
	set_float(fx, "person_step", bp->person_step);
	set_float(fx, "weight_mul", bp->weight_mul);
	set_float(fx, "exp_scale", bp->exp_scale);
	return draw_pass(rt, fx, tech, bw, bh);
}

static void filter_render(void *data, gs_effect_t *unused)
{
	UNUSED_PARAMETER(unused);
	struct filter *f = data;
	obs_source_t *target = obs_filter_get_target(f->context);
	uint32_t w = obs_source_get_base_width(target), h = obs_source_get_base_height(target);

	if (!f->downscale_fx || !f->blur_fx || !f->composite_fx || !w || !h || !f->frame_rt) {
		obs_source_skip_video_filter(f->context);
		return;
	}

	int timing = f->timing, debug = f->debug, scale = f->scale, kernel = f->kernel, radius = f->radius;
	int passes = f->passes, softening = f->edge_softening, long_side = f->long_side;
	float person_step = f->person_step;

	if (!f->pb) {
		obs_source_skip_video_filter(f->context);
		return;
	}

	const bool prev_srgb = gs_framebuffer_srgb_enabled();
	gs_enable_framebuffer_srgb(false);
	gs_blend_state_push();
	gs_blend_function(GS_BLEND_ONE, GS_BLEND_ZERO);

	/* A second draw in the same video frame reuses the first draw's frame, mask and blur. */
	bool repeat = f->rendered && f->cached_blur && f->cached_w == w && f->cached_h == h;
	bool ok = repeat || render_target_to(f, w, h);
	gs_texture_t *frame = ok ? gs_texrender_get_texture(f->frame_rt) : NULL;
	gs_texture_t *blur_out = repeat ? f->cached_blur : NULL;
	bool have_mask = repeat;

	if (frame && !repeat) {
		uint32_t mw, mh;
		pb_model_size(w, h, (uint32_t)long_side, &mw, &mh);
		if (!pb_wants_frame(f->pb)) {
			/* The model skips this frame: it still counts toward every_n_frames. */
			skip_model(f, timing);
		} else {
			set_tex(f->downscale_fx, "image", frame);
			gs_eparam_t *sp = gs_effect_get_param_by_name(f->downscale_fx, "src_size");
			gs_eparam_t *dp = gs_effect_get_param_by_name(f->downscale_fx, "dst_size");
			int src[2] = {(int)w, (int)h}, dst[2] = {(int)mw, (int)mh};
			gs_effect_set_val(sp, src, sizeof(src));
			gs_effect_set_val(dp, dst, sizeof(dst));
			gs_texture_t *small = draw_pass(f->small_rt, f->downscale_fx, "Draw", mw, mh);
			if (small)
				feed_model(f, timing, small, mw, mh);
		}
		have_mask = upload_mask(f);
	}

	if (frame && have_mask && !repeat) {
		uint32_t bw = (w + scale - 1) / scale, bh = (h + scale - 1) / scale;
		float weight_mul, exp_scale;
		blur_weights(kernel, radius, &weight_mul, &exp_scale);
		struct blur_params bp = {f->mask_tex, 1.0f / (float)bw, 1.0f / (float)bh, radius, person_step, weight_mul, exp_scale};

		/* Horizontal pass from the frame, then vertical, then the extra pairs, as cpu.rs. */
		gs_texture_t *a = blur_pass(f, &bp, "First", frame, 1.0f, 0.0f, f->blur_a, bw, bh);
		gs_texture_t *b = a ? blur_pass(f, &bp, "Accum", a, 0.0f, 1.0f, f->blur_b, bw, bh) : NULL;
		for (int i = 1; b && i < passes; i++) {
			a = blur_pass(f, &bp, "Accum", b, 1.0f, 0.0f, f->blur_a, bw, bh);
			b = a ? blur_pass(f, &bp, "Accum", a, 0.0f, 1.0f, f->blur_b, bw, bh) : NULL;
		}
		blur_out = b;
		f->cached_blur = b;
		f->cached_w = w;
		f->cached_h = h;
		f->rendered = b != NULL;
	}

	gs_blend_state_pop();

	if (frame && blur_out) {
		gs_effect_t *fx = f->composite_fx;
		set_tex(fx, "image", frame);
		set_tex(fx, "blur_tex", blur_out);
		set_tex(fx, "mask_tex", f->mask_tex);
		struct vec4 tint = {{{DEBUG_TINT[0], DEBUG_TINT[1], DEBUG_TINT[2], DEBUG_TINT_STRENGTH}}};
		gs_effect_set_vec4(gs_effect_get_param_by_name(fx, "tint"), &tint);
		set_int(fx, "softening", softening);
		set_int(fx, "debug_view", debug);
		set_float(fx, "epsilon", RENORM_EPSILON);
		while (gs_effect_loop(fx, "Draw"))
			gs_draw_sprite(NULL, 0, w, h);
	} else if (frame) {
		/* No mask yet: show the frame as it is. */
		gs_effect_t *def = obs_get_base_effect(OBS_EFFECT_DEFAULT);
		gs_effect_set_texture(gs_effect_get_param_by_name(def, "image"), frame);
		while (gs_effect_loop(def, "Draw"))
			gs_draw_sprite(frame, 0, w, h);
	}
	gs_enable_framebuffer_srgb(prev_srgb);

	if (!frame)
		obs_source_skip_video_filter(f->context);
}

static struct obs_source_info person_blur_filter = {
	.id = "person_blur_filter",
	.type = OBS_SOURCE_TYPE_FILTER,
	.output_flags = OBS_SOURCE_VIDEO,
	.get_name = filter_name,
	.create = filter_create,
	.destroy = filter_destroy,
	.update = filter_update,
	.get_defaults = set_defaults,
	.get_properties = get_properties,
	.video_tick = filter_tick,
	.video_render = filter_render,
};

bool obs_module_load(void)
{
	obs_register_source(&person_blur_filter);
	blog(LOG_INFO, "[person-blur] loaded");
	return true;
}

void obs_module_unload(void) {}

const char *obs_module_description(void)
{
	return "Person Blur: keeps the speaker sharp and blurs the background.";
}
