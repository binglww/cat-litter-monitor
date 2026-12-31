export type ExcretionType = 'urine' | 'feces' | 'both' | 'unknown'
export type EventStatus = 'confirmed' | 'visit_no_elimination' | 'suspected_straining' | 'interrupted'

export interface BoxRuler {
  width_cm: number
  depth_cm: number
  entrance_side: 'none' | 'top' | 'bottom' | 'left' | 'right'
}

export interface DashboardSummary {
  box_ruler: BoxRuler | null
  today_confirmed_count: number
  today_urine_count: number
  today_feces_count: number
  today_visit_count: number
  today_avg_duration_sec: number
  last_elim_time: string | null
  hours_since_last_elim: number | null
  camera_status: string
  camera_uptime_24h_pct: number
  active_alerts_count: number
  worker_state: string
  total_clips_collected: number
  total_dataset_frames: number
}

export interface WorkerStatus {
  running: boolean
  updated_at?: string
  mode?: string
  pose_backend: string
  model_loaded?: boolean
  fsm_state?: string
  camera_status?: string
  fps: number
  motion_ratio: number
  is_recording: boolean
  events_created?: number
  clips_created?: number
}

export interface PostureMetrics {
  body_chord_ratio_med: number | null
  body_chord_ratio_p15: number | null
  spine_bend_deg_med: number | null
  tail_deflection_deg_med: number | null
  tail_ext_ratio_med: number | null
  bbox_compactness_med: number | null
}

export interface P2Features {
  bout_count: number
  max_bout_sec: number | null
  min_bout_sec: number | null
  pose_spread: number
  posture?: PostureMetrics | null
  sand_changed_area_ratio: number | null
  sand_is_broad_burying: boolean | null
  sand_peak_score: number | null
  elim_duration_sec?: number
  total_visit_sec?: number
  pre_dig_sec?: number | null
  post_bury_sec?: number | null
}

export interface BoutSummary {
  bout_index: number
  start_time?: string | null
  end_time?: string | null
  duration_sec: number
  grid_cell: string
  x: number | null
  y: number | null
  pose_spread: number
  confidence: number
  valid_frames: number
  posture?: PostureMetrics | null
}

export interface ManualFeedbackItem {
  type: 'urine' | 'feces'
  cell: string
  x?: number | null
  y?: number | null
}

export interface LocationEstimate {
  x: number | null
  y: number | null
  grid_cell: string
  grid_row: number | null
  grid_col: number | null
  confidence: number
  method: string
  keypoints_summary?: Record<string, unknown> | null
  multi_frame_stats?: {
    fused_pose_xy?: [number, number] | null
    pose_spread?: number
    pose_confidence?: number
    bouts?: BoutSummary[]
    manual_feedback?: ManualFeedbackItem[]
    p2_features?: P2Features
  } | null
  sand_diff_result?: {
    has_change: boolean
    changed_area_ratio: number
    is_broad_burying: boolean
    localized: boolean
    centroid_norm: [number, number] | null
    peak_score: number
  } | null
  manual_feedback_cell: string | null
}

export interface EliminationEvent {
  event_id: string
  enter_time: string
  elim_start_time: string | null
  elim_end_time: string | null
  exit_time: string
  duration_sec: number
  total_visit_sec: number
  confidence: number
  status: EventStatus
  excretion_type: ExcretionType
  snapshot_enter: string | null
  snapshot_squat: string | null
  snapshot_post_squat: string | null
  snapshot_before: string | null
  snapshot_after: string | null
  clip_path: string | null
  notes: string | null
  location: LocationEstimate | null
}

export interface CalibrationConfig {
  box_corners: [number, number][]
  frame_width: number
  frame_height: number
  drop_lambda: number
  parallax_kappa: number
  updated_at?: string | null
}

export interface HeatmapCell {
  grid_cell: string
  row: number
  col: number
  count: number
  ratio: number
}

export interface HeatmapResponse {
  days: number
  total_located: number
  unknown_count: number
  cells: HeatmapCell[]
}

export interface DailyTrendPoint {
  date: string
  confirmed_count: number
  urine_count: number
  feces_count: number
  visit_count: number
  avg_duration_sec: number
}

export interface AlertRecord {
  id: number
  created_at: string
  severity: 'info' | 'warning' | 'critical'
  alert_type: string
  message: string
  acknowledged: boolean
}

export interface MotionClip {
  id: number
  created_at: string
  ended_at: string
  duration_sec: number
  frame_count: number
  extracted_frames: number
  clip_path: string
  peak_motion_ratio: number
  event_id: string | null
}

export type AnnotationStatus = 'prelabeled' | 'verified' | 'negative' | 'skipped'

export interface AnnotationItem {
  id: string
  filename: string
  width: number
  height: number
  status: AnnotationStatus
  source?: string
  det_conf?: number | null
  bbox: [number, number, number, number] | null
  keypoints: [number, number, number][]
}

export interface AnnotationCounts {
  total: number
  verified: number
  prelabeled: number
  negative: number
  skipped: number
  ready_for_train: number
}
