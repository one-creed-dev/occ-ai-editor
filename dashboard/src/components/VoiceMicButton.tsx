"use client";

import React, { useEffect, useRef, useState } from "react";
import { Loader2, Mic, Square } from "lucide-react";
import { api } from "@/lib/api";

interface VoiceMicButtonProps {
  onTranscript: (text: string) => void;
  disabled?: boolean;
  compact?: boolean;
}

export function VoiceMicButton({
  onTranscript,
  disabled = false,
  compact = false,
}: VoiceMicButtonProps) {
  const [recording, setRecording] = useState(false);
  const [transcribing, setTranscribing] = useState(false);
  const [elapsedSec, setElapsedSec] = useState(0);
  const [micError, setMicError] = useState<string | null>(null);

  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const timerRef = useRef<ReturnType<typeof setInterval> | null>(null);

  useEffect(() => {
    return () => {
      if (timerRef.current) clearInterval(timerRef.current);
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((t) => t.stop());
      }
    };
  }, []);

  const stopRecording = () => {
    if (timerRef.current) {
      clearInterval(timerRef.current);
      timerRef.current = null;
    }
    if (mediaRecorderRef.current && mediaRecorderRef.current.state !== "inactive") {
      mediaRecorderRef.current.stop();
    }
    setRecording(false);
  };

  const startRecording = async () => {
    setMicError(null);
    if (typeof window === "undefined" || !navigator.mediaDevices?.getUserMedia) {
      setMicError("Microphone unavailable in this browser.");
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      streamRef.current = stream;
      chunksRef.current = [];

      const mimeType = MediaRecorder.isTypeSupported("audio/webm;codecs=opus")
        ? "audio/webm;codecs=opus"
        : MediaRecorder.isTypeSupported("audio/webm")
        ? "audio/webm"
        : "";

      const recorder = mimeType
        ? new MediaRecorder(stream, { mimeType })
        : new MediaRecorder(stream);
      mediaRecorderRef.current = recorder;

      recorder.ondataavailable = (ev) => {
        if (ev.data && ev.data.size > 0) {
          chunksRef.current.push(ev.data);
        }
      };

      recorder.onstop = async () => {
        stream.getTracks().forEach((t) => t.stop());
        streamRef.current = null;

        const blob = new Blob(chunksRef.current, {
          type: mimeType || "audio/webm",
        });
        if (blob.size < 200) {
          setMicError("Recording too short — try speaking a bit longer.");
          return;
        }
        setTranscribing(true);
        try {
          const res = await api.transcribeVoice(blob);
          if (res.text && res.text.trim()) {
            onTranscript(res.text.trim());
          } else {
            setMicError("No speech detected — try speaking closer to the mic.");
          }
        } catch (err) {
          setMicError(err instanceof Error ? err.message : "Voice transcription failed.");
        } finally {
          setTranscribing(false);
        }
      };

      recorder.start();
      setElapsedSec(0);
      setRecording(true);
      timerRef.current = setInterval(() => {
        setElapsedSec((s) => s + 1);
      }, 1000);
    } catch (err) {
      setMicError(
        err instanceof Error ? err.message : "Microphone permission denied."
      );
      setRecording(false);
    }
  };

  const handleToggle = () => {
    if (transcribing || disabled) return;
    if (recording) {
      stopRecording();
    } else {
      void startRecording();
    }
  };

  return (
    <div className="inline-flex flex-col items-end gap-1">
      <button
        type="button"
        onClick={handleToggle}
        disabled={disabled || transcribing}
        title={
          recording
            ? "Stop recording and transcribe voice feedback"
            : "Speak feedback directly into the note box (local Whisper)"
        }
        className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-xs font-semibold transition disabled:opacity-40 ${
          recording
            ? "border-red-400 bg-red-500/20 text-red-200 animate-pulse"
            : transcribing
            ? "border-amber-400/40 bg-amber-400/10 text-amber-200"
            : "border-zinc-700 bg-zinc-800 text-zinc-200 hover:border-amber-400/60 hover:text-amber-200"
        }`}
      >
        {transcribing ? (
          <>
            <Loader2 className="h-3.5 w-3.5 animate-spin" />
            {!compact && <span>Transcribing...</span>}
          </>
        ) : recording ? (
          <>
            <Square className="h-3 w-3 fill-red-400 text-red-400" />
            <span>Stop ({elapsedSec}s)</span>
          </>
        ) : (
          <>
            <Mic className="h-3.5 w-3.5 text-amber-400" />
            {!compact && <span>Speak</span>}
          </>
        )}
      </button>
      {micError && (
        <span className="text-[10px] text-red-400 max-w-[220px] text-right">
          {micError}
        </span>
      )}
    </div>
  );
}
