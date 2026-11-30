/* The few calls of x264 that MP4 saving needs, built against the x264.h of the copy linked, so
 * the Rust side never depends on the layout of x264's structures (which change between its
 * versions). See build.rs for how x264 is found, and src/mp4.rs for the Rust side. */

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <x264.h>

typedef struct {
    x264_t *enc;
    x264_picture_t pic;
    int width, height;
} fsb_x264;

/* An encoder for 8-bit 4:2:0 pictures `width` by `height` (both even), at `fps_num`/`fps_den`
 * frames a second, with x264's preset `preset`, constant quality `crf`, H.264 profile `profile`
 * and `threads` threads (0: x264 chooses). Pictures are numbered 0, 1, 2, ... in frames. Output
 * NAL units have 4-byte lengths in front (as in an MP4), and the SPS and PPS are only given by
 * fsb_x264_headers. NULL if x264 refuses the settings. */
fsb_x264 *fsb_x264_open(int width, int height, int fps_num, int fps_den, float crf, int threads, const char *preset, const char *profile)
{
    x264_param_t p;
    if (x264_param_default_preset(&p, preset, NULL) < 0)
        return NULL;
    p.i_log_level = X264_LOG_ERROR;
    p.i_csp = X264_CSP_I420;
    p.i_width = width;
    p.i_height = height;
    p.i_threads = threads > 0 ? threads : X264_THREADS_AUTO;
    p.i_fps_num = fps_num;
    p.i_fps_den = fps_den;
    p.i_timebase_num = fps_den;
    p.i_timebase_den = fps_num;
    p.b_vfr_input = 0;
    p.rc.i_rc_method = X264_RC_CRF;
    p.rc.f_rf_constant = crf;
    p.b_annexb = 0;
    p.b_repeat_headers = 0;
    /* BT.709, limited range: what the pictures are converted to, and what players assume. */
    p.vui.i_colorprim = 1;
    p.vui.i_transfer = 1;
    p.vui.i_colmatrix = 1;
    p.vui.b_fullrange = 0;
    if (x264_param_apply_profile(&p, profile) < 0)
        return NULL;
    fsb_x264 *s = calloc(1, sizeof *s);
    if (!s)
        return NULL;
    s->enc = x264_encoder_open(&p);
    if (!s->enc) {
        free(s);
        return NULL;
    }
    x264_picture_init(&s->pic);
    s->pic.img.i_csp = X264_CSP_I420;
    s->pic.img.i_plane = 3;
    s->width = width;
    s->height = height;
    return s;
}

/* The SPS and PPS, without their lengths in front. Valid until the next call. 0 on success. */
int fsb_x264_headers(fsb_x264 *s, const uint8_t **sps, int *sps_len, const uint8_t **pps, int *pps_len)
{
    x264_nal_t *nal;
    int n = 0;
    *sps = *pps = NULL;
    *sps_len = *pps_len = 0;
    if (x264_encoder_headers(s->enc, &nal, &n) < 0)
        return -1;
    for (int i = 0; i < n; i++) {
        if (nal[i].i_payload <= 4)
            continue;
        if (nal[i].i_type == NAL_SPS) {
            *sps = nal[i].p_payload + 4;
            *sps_len = nal[i].i_payload - 4;
        } else if (nal[i].i_type == NAL_PPS) {
            *pps = nal[i].p_payload + 4;
            *pps_len = nal[i].i_payload - 4;
        }
    }
    return *sps && *pps ? 0 : -1;
}

/* Encode picture number `pts` (planes Y, U, V of a w*h*3/2 buffer), or with `yuv` NULL, one of
 * the pictures still held. Returns the bytes of the frame that came out (0 if none yet, < 0 on
 * an error), with its data in `data` (valid until the next call), its picture number, its decode
 * number (from x264: may start below 0) and whether it is a keyframe. */
int fsb_x264_encode(fsb_x264 *s, const uint8_t *yuv, int64_t pts, const uint8_t **data, int64_t *pts_out, int64_t *dts_out, int *key)
{
    x264_nal_t *nal;
    int n = 0, r;
    x264_picture_t out;
    if (yuv) {
        int w = s->width, h = s->height;
        s->pic.img.plane[0] = (uint8_t *)yuv;
        s->pic.img.plane[1] = (uint8_t *)yuv + w * h;
        s->pic.img.plane[2] = (uint8_t *)yuv + w * h + (w / 2) * (h / 2);
        s->pic.img.i_stride[0] = w;
        s->pic.img.i_stride[1] = w / 2;
        s->pic.img.i_stride[2] = w / 2;
        s->pic.i_pts = pts;
        s->pic.i_type = X264_TYPE_AUTO;
        r = x264_encoder_encode(s->enc, &nal, &n, &s->pic, &out);
    } else {
        r = x264_encoder_encode(s->enc, &nal, &n, NULL, &out);
    }
    if (r <= 0 || n <= 0)
        return r < 0 ? r : 0;
    /* x264 puts the NAL units of a frame one after another in memory. */
    *data = nal[0].p_payload;
    *pts_out = out.i_pts;
    *dts_out = out.i_dts;
    *key = out.b_keyframe;
    return r;
}

/* Pictures given but not yet out. */
int fsb_x264_delayed(fsb_x264 *s)
{
    return x264_encoder_delayed_frames(s->enc);
}

void fsb_x264_close(fsb_x264 *s)
{
    if (!s)
        return;
    x264_encoder_close(s->enc);
    free(s);
}
