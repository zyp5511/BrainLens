# Local video and EEG review

Open a registered recording in **Waveform Reader** and expand **Synchronized video** above the event queue. Selecting an EEG event or cursor seeks the corresponding frame. During video playback the orange cursor tracks EEG time. **Video → EEG** opens the current frame in the waveform and time-frequency views. A camera or acquisition gap interrupts synchronization. Closing the panel or changing recordings releases the media player.

## Register the clock relationship

Put the video under the recording's directory. Create an adjacent sidecar with the same recording stem and the suffix `.video.json`, for example `study.edf`, `study.video.json`, and `camera.webm`. The next time the panel opens it reads the sidecar. The browser must support the actual media codec. VP8 WebM is covered by the browser test.

The following example has two markers observed simultaneously on both devices. EEG times are seconds since recording start, including acquisition gaps. Video times are seconds from the start of the media file. The sidecar fits a linear offset and clock rate for each segment.

```json
{
  "schema_version": 1,
  "source": "Two light pulses visible on the EEG marker channel and camera",
  "video": {"path": "camera.webm", "duration_seconds": 12, "fps": 25},
  "eeg_start_seconds": 0,
  "eeg_end_seconds": 10,
  "anchors": [
    {"label": "start pulse", "eeg_seconds": 0, "video_seconds": 1},
    {"label": "end pulse", "eeg_seconds": 10, "video_seconds": 11.08}
  ],
  "gaps": [
    {"eeg_start_seconds": 5, "eeg_end_seconds": 6, "reason": "camera paused"}
  ]
}
```

Use at least two well-separated calibration markers per segment. For a restart or clock change, use a top-level `segments` list whose entries each contain an `id`, `video`, `eeg_start_seconds`, `eeg_end_seconds`, and their own `anchors`. Include the recording's `recording_fingerprint` and the video's `sha256` when available. Known camera gaps belong in the sidecar. The reader also honors acquisition gaps in the registered EEG.

A second pair of independent events can check the fitted relationship. In the engineering fixture, two EEG pulses occurred at 2.020 s and 8.020 s. Chrome decoded the corresponding green and red flashes at 3.040 s and 9.080 s in the VP8 stream. The absolute EEG timing errors after applying the fitted clock were 3.81 ms and 4.13 ms. The camera frame interval was 40 ms. These results describe the synthetic fixture.

## Local HTTP

`GET /api/video-sync` takes `case`, `recording` and an optional expected `recording_fingerprint`. Use the returned fingerprint and `sync_id` for subsequent requests. `GET /api/video-sync/map` accepts one of `eeg_seconds` or `video_seconds`; the reverse direction also requires `segment_id`. A gap response has no mapped timestamp.

`GET /api/video-media` accepts the case, recording, fingerprint, sync ID and segment ID. It streams verified local bytes and supports byte `Range` and `HEAD`. Shared conference archives contain no video. Local video playback requires a recording with a sidecar and matching media files.
