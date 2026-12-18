// What demo/pipeline.py's describe() sends. The static gallery holds the same JSON as files.

export type Rival = "jpeg" | "webp";

export interface Stats {
  bytes: number;
  bpp: number;
  psnr?: number | null;
  ms_ssim?: number | null;
  setting?: number; // JPEG / WebP quality that was used
}

export interface SmallMap {
  rows: number;
  cols: number;
  min: number;
  max: number;
  across: number; // cells the photo covers: the rest is padding
  down: number;
  data: string; // rows x cols bytes, base64
}

export interface Result {
  quality: number;
  width: number;
  height: number;
  png_bytes: number;
  scaled_from?: [number, number] | null;
  images: { decoded: string; original?: string; jpeg?: string; webp?: string };
  lz: string;
  stats: { latentzip: Stats; jpeg?: Stats; webp?: Stats };
  time: { encode_ms: number | null; decode_ms: number; device: string };
  channel: number;
  maps: Record<"y" | "z" | "mean" | "scale" | "bits", SmallMap>;
  file: {
    bytes: number;
    header_bytes: number;
    z_bytes: number;
    y_bytes: number;
    header: { name: string; hex: string; value: string }[];
  };
}

export interface Info {
  live: boolean;
  images: string[];
  device: string;
  max_side?: number;
}

export interface RateDistortion {
  curves: Record<"LatentZip" | "JPEG" | "WebP", [number, number, number][]>; // bpp, PSNR, MS-SSIM
  bd_rate: Record<"JPEG" | "WebP", { psnr: number; ms_ssim: number }>;
}
