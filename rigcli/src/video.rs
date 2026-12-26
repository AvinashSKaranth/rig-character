//! Minimal self-contained MP4 writer: H.264 Constrained Baseline with all-I_PCM macroblocks
//! (every frame is an IDR picture whose macroblocks carry raw PCM samples) muxed into a
//! single-track ISO BMFF (MP4) container. No ffmpeg / codec library dependency, bit-exact
//! frames, and playable by any H.264 decoder (browsers, VLC, QuickTime, Windows Media).

use image::RgbaImage;
use std::fs;
use std::path::Path;

struct BitWriter {
    bytes: Vec<u8>,
    cur: u32,
    n: u32,
}

impl BitWriter {
    fn new() -> Self {
        Self { bytes: Vec::new(), cur: 0, n: 0 }
    }
    fn put_bit(&mut self, b: u32) {
        self.cur = (self.cur << 1) | (b & 1);
        self.n += 1;
        if self.n == 8 {
            self.bytes.push(self.cur as u8);
            self.cur = 0;
            self.n = 0;
        }
    }
    fn put_bits(&mut self, v: u32, n: u32) {
        for i in (0..n).rev() {
            self.put_bit((v >> i) & 1);
        }
    }
    fn ue(&mut self, v: u32) {
        let x = v + 1;
        let len = 32 - x.leading_zeros();
        for _ in 0..(len - 1) {
            self.put_bit(0);
        }
        self.put_bits(x, len);
    }
    fn se(&mut self, v: i32) {
        let k = if v <= 0 { (-v) as u32 * 2 } else { v as u32 * 2 - 1 };
        self.ue(k);
    }
    fn align_zero(&mut self) {
        while self.n != 0 {
            self.put_bit(0);
        }
    }
    fn push_byte(&mut self, b: u8) {
        debug_assert_eq!(self.n, 0);
        self.bytes.push(b);
    }
    fn rbsp_trailing(&mut self) {
        self.put_bit(1);
        self.align_zero();
    }
    fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }
}

/// RBSP -> EBSP: insert emulation_prevention_three_byte after 00 00 before 00..03.
fn ebsp(rbsp: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(rbsp.len() + rbsp.len() / 32 + 8);
    let mut zeros = 0usize;
    for &b in rbsp {
        if zeros >= 2 && b <= 3 {
            out.push(3);
            zeros = 0;
        }
        out.push(b);
        if b == 0 {
            zeros += 1;
        } else {
            zeros = 0;
        }
    }
    out
}

fn sps_nal(w_mbs: u32, h_mbs: u32) -> Vec<u8> {
    let mut w = BitWriter::new();
    w.put_bits(66, 8); // profile_idc = Baseline
    w.put_bits(0xC0, 8); // constraint_set0_flag | constraint_set1_flag
    w.put_bits(40, 8); // level_idc = 4.0
    w.ue(0); // seq_parameter_set_id
    w.ue(0); // log2_max_frame_num_minus4 -> frame_num is 4 bits
    w.ue(0); // pic_order_cnt_type = 0
    w.ue(0); // log2_max_pic_order_cnt_lsb_minus4 -> POC LSB is 4 bits
    w.ue(0); // max_num_ref_frames (IDR-only stream)
    w.put_bit(0); // gaps_in_frame_num_value_allowed_flag
    w.ue(w_mbs - 1); // pic_width_in_mbs_minus1
    w.ue(h_mbs - 1); // pic_height_in_map_units_minus1
    w.put_bit(1); // frame_mbs_only_flag
    w.put_bit(1); // direct_8x8_inference_flag
    w.put_bit(0); // frame_cropping_flag
    w.put_bit(0); // vui_parameters_present_flag
    w.rbsp_trailing();
    let mut nal = vec![0x67u8]; // nal_ref_idc = 3, nal_unit_type = 7 (SPS)
    nal.extend(ebsp(&w.into_bytes()));
    nal
}

fn pps_nal() -> Vec<u8> {
    let mut w = BitWriter::new();
    w.ue(0); // pic_parameter_set_id
    w.ue(0); // seq_parameter_set_id
    w.put_bit(0); // entropy_coding_mode_flag = CAVLC
    w.put_bit(0); // bottom_field_pic_order_in_frame_present_flag
    w.ue(0); // num_slice_groups_minus1
    w.ue(0); // num_ref_idx_l0_default_active_minus1
    w.ue(0); // num_ref_idx_l1_default_active_minus1
    w.put_bit(0); // weighted_pred_flag
    w.put_bits(0, 2); // weighted_bipred_idc
    w.se(0); // pic_init_qp_minus26
    w.se(0); // pic_init_qs_minus26
    w.se(0); // chroma_qp_index_offset
    w.put_bit(1); // deblocking_filter_control_present_flag
    w.put_bit(0); // constrained_intra_pred_flag
    w.put_bit(0); // redundant_pic_cnt_present_flag
    w.rbsp_trailing();
    let mut nal = vec![0x68u8]; // nal_ref_idc = 3, nal_unit_type = 8 (PPS)
    nal.extend(ebsp(&w.into_bytes()));
    nal
}

/// Planar YUV 4:2:0 frame padded to macroblock multiples.
struct Yuv {
    y: Vec<u8>,
    u: Vec<u8>,
    v: Vec<u8>,
    w_mbs: usize,
    h_mbs: usize,
    w: usize,
    h: usize,
}

fn rgb_to_yuv420(frame: &RgbaImage) -> Yuv {
    let (w0, h0) = frame.dimensions();
    let w = ((w0 as usize + 15) / 16) * 16;
    let h = ((h0 as usize + 15) / 16) * 16;
    // Edge-replicated padded RGB buffer.
    let mut rgb = vec![0u8; w * h * 3];
    for y in 0..h {
        let sy = (y.min(h0 as usize - 1)) as u32;
        for x in 0..w {
            let sx = (x.min(w0 as usize - 1)) as u32;
            let p = frame.get_pixel(sx, sy);
            let o = (y * w + x) * 3;
            rgb[o] = p[0];
            rgb[o + 1] = p[1];
            rgb[o + 2] = p[2];
        }
    }
    let mut y_plane = vec![0u8; w * h];
    for i in 0..w * h {
        let r = rgb[i * 3] as f32;
        let g = rgb[i * 3 + 1] as f32;
        let b = rgb[i * 3 + 2] as f32;
        let y = 16.0 + (65.738 * r + 129.057 * g + 25.064 * b) / 256.0;
        y_plane[i] = y.round().clamp(16.0, 235.0) as u8;
    }
    let cw = w / 2;
    let ch = h / 2;
    let mut u_plane = vec![0u8; cw * ch];
    let mut v_plane = vec![0u8; cw * ch];
    for cy in 0..ch {
        for cx in 0..cw {
            let (mut r, mut g, mut b) = (0.0f32, 0.0f32, 0.0f32);
            for dy in 0..2 {
                for dx in 0..2 {
                    let o = ((cy * 2 + dy) * w + (cx * 2 + dx)) * 3;
                    r += rgb[o] as f32;
                    g += rgb[o + 1] as f32;
                    b += rgb[o + 2] as f32;
                }
            }
            r *= 0.25;
            g *= 0.25;
            b *= 0.25;
            let u = 128.0 + (-37.945 * r - 74.494 * g + 112.439 * b) / 256.0;
            let v = 128.0 + (112.439 * r - 94.154 * g - 18.285 * b) / 256.0;
            u_plane[cy * cw + cx] = u.round().clamp(16.0, 240.0) as u8;
            v_plane[cy * cw + cx] = v.round().clamp(16.0, 240.0) as u8;
        }
    }
    Yuv { y: y_plane, u: u_plane, v: v_plane, w_mbs: w / 16, h_mbs: h / 16, w, h }
}

/// One IDR picture containing a single I slice whose macroblocks are all I_PCM.
fn idr_nal(f: &Yuv, idr_pic_id: u32) -> Vec<u8> {
    let mut w = BitWriter::new();
    w.ue(0); // first_mb_in_slice
    w.ue(7); // slice_type = I (all slices in picture I)
    w.ue(0); // pic_parameter_set_id
    w.put_bits(0, 4); // frame_num (4 bits); IDR pictures always carry frame_num 0
    w.ue(idr_pic_id); // must differ between consecutive IDR pictures
    w.put_bits(0, 4); // pic_order_cnt_lsb (4 bits); IDR resets POC to 0
    w.put_bit(0); // no_output_of_prior_pics_flag
    w.put_bit(0); // long_term_reference_flag
    w.se(0); // slice_qp_delta
    w.ue(1); // disable_deblocking_filter_idc = 1 (keep PCM samples untouched)
    let cw = f.w / 2;
    for my in 0..f.h_mbs {
        for mx in 0..f.w_mbs {
            w.ue(25); // mb_type = I_PCM in an I slice
            w.align_zero(); // pcm_alignment_zero_bit
            for y in 0..16 {
                let row = (my * 16 + y) * f.w + mx * 16;
                for x in 0..16 {
                    w.push_byte(f.y[row + x]);
                }
            }
            for y in 0..8 {
                let row = (my * 8 + y) * cw + mx * 8;
                for x in 0..8 {
                    w.push_byte(f.u[row + x]);
                }
            }
            for y in 0..8 {
                let row = (my * 8 + y) * cw + mx * 8;
                for x in 0..8 {
                    w.push_byte(f.v[row + x]);
                }
            }
        }
    }
    w.rbsp_trailing();
    let mut nal = vec![0x65u8]; // nal_ref_idc = 3, nal_unit_type = 5 (IDR slice)
    nal.extend(ebsp(&w.into_bytes()));
    nal
}

fn bx(kind: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let mut v = Vec::with_capacity(8 + payload.len());
    v.extend_from_slice(&((payload.len() + 8) as u32).to_be_bytes());
    v.extend_from_slice(kind);
    v.extend_from_slice(payload);
    v
}

fn fb(kind: &[u8; 4], version: u8, flags: u32, payload: &[u8]) -> Vec<u8> {
    let mut p = Vec::with_capacity(4 + payload.len());
    p.push(version);
    p.extend_from_slice(&flags.to_be_bytes()[1..4]);
    p.extend_from_slice(payload);
    bx(kind, &p)
}

/// Mux samples (each = length-prefixed NAL) into a single-track MP4.
fn mux_mp4(sps: &[u8], pps: &[u8], samples: &[Vec<u8>], w: u16, h: u16, timescale: u32, delta: u32) -> Vec<u8> {
    let n = samples.len() as u32;
    let media_dur = n * delta;
    let movie_dur = ((media_dur as u64 * 1000) / timescale as u64) as u32;
    let mut ftyp = Vec::new();
    ftyp.extend_from_slice(b"isom");
    ftyp.extend_from_slice(&512u32.to_be_bytes());
    for b in [b"isom", b"iso2", b"avc1", b"mp41"] {
        ftyp.extend_from_slice(b);
    }
    let ftyp = bx(b"ftyp", &ftyp);

    let mut mdat_payload = Vec::new();
    let mut sizes: Vec<u32> = Vec::with_capacity(samples.len());
    for s in samples {
        mdat_payload.extend_from_slice(&(s.len() as u32).to_be_bytes());
        mdat_payload.extend_from_slice(s);
        sizes.push((s.len() + 4) as u32);
    }
    let chunk_offset = (ftyp.len() + 8) as u32;
    let mdat = bx(b"mdat", &mdat_payload);

    // avcC
    let mut avcc = Vec::new();
    avcc.extend_from_slice(&[1, 66, 0xC0, 40, 0xFF, 0xE1]);
    avcc.extend_from_slice(&(sps.len() as u16).to_be_bytes());
    avcc.extend_from_slice(sps);
    avcc.push(1);
    avcc.extend_from_slice(&(pps.len() as u16).to_be_bytes());
    avcc.extend_from_slice(pps);
    let avcc = bx(b"avcC", &avcc);

    let mut avc1 = Vec::new();
    avc1.extend_from_slice(&[0u8; 6]);
    avc1.extend_from_slice(&1u16.to_be_bytes()); // data_reference_index
    avc1.extend_from_slice(&[0u8; 16]);
    avc1.extend_from_slice(&w.to_be_bytes());
    avc1.extend_from_slice(&h.to_be_bytes());
    avc1.extend_from_slice(&0x0048_0000u32.to_be_bytes());
    avc1.extend_from_slice(&0x0048_0000u32.to_be_bytes());
    avc1.extend_from_slice(&0u32.to_be_bytes());
    avc1.extend_from_slice(&1u16.to_be_bytes()); // frame_count
    avc1.extend_from_slice(&[0u8; 32]); // compressorname
    avc1.extend_from_slice(&0x0018u16.to_be_bytes());
    avc1.extend_from_slice(&0xFFFFu16.to_be_bytes());
    avc1.extend_from_slice(&avcc);
    let avc1 = bx(b"avc1", &avc1);
    let mut stsd_p = Vec::new();
    stsd_p.extend_from_slice(&1u32.to_be_bytes());
    stsd_p.extend_from_slice(&avc1);
    let stsd = fb(b"stsd", 0, 0, &stsd_p);

    let matrix: [u32; 9] = [0x0001_0000, 0, 0, 0, 0x0001_0000, 0, 0, 0, 0x4000_0000];

    // stts
    let mut stts_p = Vec::new();
    stts_p.extend_from_slice(&1u32.to_be_bytes());
    stts_p.extend_from_slice(&n.to_be_bytes());
    stts_p.extend_from_slice(&delta.to_be_bytes());
    let stts = fb(b"stts", 0, 0, &stts_p);

    // stss: every frame is a sync sample
    let mut stss_p = Vec::new();
    stss_p.extend_from_slice(&n.to_be_bytes());
    for i in 0..n {
        stss_p.extend_from_slice(&(i + 1).to_be_bytes());
    }
    let stss = fb(b"stss", 0, 0, &stss_p);

    // stsc: one chunk holding all samples
    let mut stsc_p = Vec::new();
    stsc_p.extend_from_slice(&1u32.to_be_bytes());
    stsc_p.extend_from_slice(&1u32.to_be_bytes());
    stsc_p.extend_from_slice(&n.to_be_bytes());
    stsc_p.extend_from_slice(&1u32.to_be_bytes());
    let stsc = fb(b"stsc", 0, 0, &stsc_p);

    // stsz
    let mut stsz_p = Vec::new();
    stsz_p.extend_from_slice(&0u32.to_be_bytes());
    stsz_p.extend_from_slice(&n.to_be_bytes());
    for s in &sizes {
        stsz_p.extend_from_slice(&s.to_be_bytes());
    }
    let stsz = fb(b"stsz", 0, 0, &stsz_p);

    // stco
    let mut stco_p = Vec::new();
    stco_p.extend_from_slice(&1u32.to_be_bytes());
    stco_p.extend_from_slice(&chunk_offset.to_be_bytes());
    let stco = fb(b"stco", 0, 0, &stco_p);

    let mut stbl_p = Vec::new();
    for b in [stsd, stts, stss, stsc, stsz, stco] {
        stbl_p.extend_from_slice(&b);
    }
    let stbl = bx(b"stbl", &stbl_p);

    let mut vmhd_p = Vec::new();
    vmhd_p.extend_from_slice(&[0u8; 8]); // graphicsmode + opcolor
    let vmhd = fb(b"vmhd", 0, 1, &vmhd_p);

    let url = fb(b"url ", 0, 1, &[]);
    let mut dref_p = Vec::new();
    dref_p.extend_from_slice(&1u32.to_be_bytes());
    dref_p.extend_from_slice(&url);
    let dref = fb(b"dref", 0, 0, &dref_p);
    let dinf = bx(b"dinf", &dref);

    let mut minf_p = Vec::new();
    for b in [vmhd, dinf, stbl] {
        minf_p.extend_from_slice(&b);
    }
    let minf = bx(b"minf", &minf_p);

    let mut hdlr_p = Vec::new();
    hdlr_p.extend_from_slice(&0u32.to_be_bytes());
    hdlr_p.extend_from_slice(b"vide");
    hdlr_p.extend_from_slice(&[0u8; 12]);
    hdlr_p.extend_from_slice(b"VideoHandler\0");
    let hdlr = fb(b"hdlr", 0, 0, &hdlr_p);

    let mut mdhd_p = Vec::new();
    mdhd_p.extend_from_slice(&0u32.to_be_bytes());
    mdhd_p.extend_from_slice(&0u32.to_be_bytes());
    mdhd_p.extend_from_slice(&timescale.to_be_bytes());
    mdhd_p.extend_from_slice(&media_dur.to_be_bytes());
    mdhd_p.extend_from_slice(&0x55C4u16.to_be_bytes()); // 'und'
    mdhd_p.extend_from_slice(&0u16.to_be_bytes());
    let mdhd = fb(b"mdhd", 0, 0, &mdhd_p);

    let mut mdia_p = Vec::new();
    for b in [mdhd, hdlr, minf] {
        mdia_p.extend_from_slice(&b);
    }
    let mdia = bx(b"mdia", &mdia_p);

    let mut tkhd_p = Vec::new();
    tkhd_p.extend_from_slice(&0u32.to_be_bytes());
    tkhd_p.extend_from_slice(&0u32.to_be_bytes());
    tkhd_p.extend_from_slice(&1u32.to_be_bytes()); // track_ID
    tkhd_p.extend_from_slice(&0u32.to_be_bytes());
    tkhd_p.extend_from_slice(&movie_dur.to_be_bytes());
    tkhd_p.extend_from_slice(&[0u8; 8]);
    tkhd_p.extend_from_slice(&[0u8; 4]); // layer + alternate_group
    tkhd_p.extend_from_slice(&[0u8; 4]); // volume + reserved
    for m in matrix {
        tkhd_p.extend_from_slice(&m.to_be_bytes());
    }
    tkhd_p.extend_from_slice(&((w as u32) << 16).to_be_bytes());
    tkhd_p.extend_from_slice(&((h as u32) << 16).to_be_bytes());
    let tkhd = fb(b"tkhd", 0, 3, &tkhd_p);

    let mut trak_p = Vec::new();
    for b in [tkhd, mdia] {
        trak_p.extend_from_slice(&b);
    }
    let trak = bx(b"trak", &trak_p);

    let mut mvhd_p = Vec::new();
    mvhd_p.extend_from_slice(&0u32.to_be_bytes());
    mvhd_p.extend_from_slice(&0u32.to_be_bytes());
    mvhd_p.extend_from_slice(&1000u32.to_be_bytes());
    mvhd_p.extend_from_slice(&movie_dur.to_be_bytes());
    mvhd_p.extend_from_slice(&0x0001_0000u32.to_be_bytes());
    mvhd_p.extend_from_slice(&0x0100u16.to_be_bytes());
    mvhd_p.extend_from_slice(&0u16.to_be_bytes());
    mvhd_p.extend_from_slice(&[0u8; 8]);
    for m in matrix {
        mvhd_p.extend_from_slice(&m.to_be_bytes());
    }
    mvhd_p.extend_from_slice(&[0u8; 24]);
    mvhd_p.extend_from_slice(&2u32.to_be_bytes());
    let mvhd = fb(b"mvhd", 0, 0, &mvhd_p);

    let mut moov_p = Vec::new();
    for b in [mvhd, trak] {
        moov_p.extend_from_slice(&b);
    }
    let moov = bx(b"moov", &moov_p);

    let mut out = Vec::with_capacity(ftyp.len() + mdat.len() + moov.len());
    out.extend_from_slice(&ftyp);
    out.extend_from_slice(&mdat);
    out.extend_from_slice(&moov);
    out
}

/// Encode RGBA frames into an H.264/MP4 file at `fps`. Returns (encoded_width, encoded_height, bytes).
pub fn write_mp4(path: &Path, frames: &[RgbaImage], fps: f32) -> Result<(u32, u32, usize), String> {
    if frames.is_empty() {
        return Err("no frames to encode".into());
    }
    let (w, h) = frames[0].dimensions();
    if w == 0 || h == 0 {
        return Err("empty frame".into());
    }
    let yuvs: Vec<Yuv> = frames.iter().map(rgb_to_yuv420).collect();
    let em_w = yuvs[0].w as u32;
    let em_h = yuvs[0].h as u32;
    let w_mbs = yuvs[0].w_mbs as u32;
    let h_mbs = yuvs[0].h_mbs as u32;
    let sps = sps_nal(w_mbs, h_mbs);
    let pps = pps_nal();
    let samples: Vec<Vec<u8>> = yuvs.iter().enumerate().map(|(i, f)| idr_nal(f, (i % 2) as u32)).collect();
    let timescale: u32 = 12000;
    let delta = ((timescale as f32) / fps.max(1.0)).round().max(1.0) as u32;
    let mp4 = mux_mp4(&sps, &pps, &samples, em_w as u16, em_h as u16, timescale, delta);
    if let Some(p) = path.parent() {
        fs::create_dir_all(p).map_err(|e| format!("cannot create {}: {e}", p.display()))?;
    }
    fs::write(path, &mp4).map_err(|e| format!("cannot write {}: {e}", path.display()))?;
    Ok((em_w, em_h, mp4.len()))
}
