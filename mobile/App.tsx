import AsyncStorage from '@react-native-async-storage/async-storage';
import * as DocumentPicker from 'expo-document-picker';
import { StatusBar } from 'expo-status-bar';
import React, { useCallback, useEffect, useMemo, useState } from 'react';
import {
  Animated,
  Alert,
  Easing,
  KeyboardAvoidingView,
  Modal,
  Platform,
  Pressable,
  ScrollView,
  StyleSheet,
  Text,
  TextInput,
  View,
} from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';

const DEFAULT_SERVER = process.env.EXPO_PUBLIC_API_URL?.trim() || 'http://192.168.1.20:8000';
const SERVER_KEY = 'voicecheck.serverUrl';
const MAX_BYTES = 80 * 1024 * 1024;
const MIN_ANALYSIS_DISPLAY_MS = 3500;

type AudioFile = { uri: string; name: string; size?: number; mimeType?: string | null };
type ModelStatus = {
  model_ready: boolean;
  device?: string;
  model_name?: string;
  provenance?: string;
  message?: string;
};
type Analysis = {
  status: string;
  score_bonafide?: number;
  score_is_calibrated_probability?: boolean;
  segments?: number[];
  quality?: { duration_seconds?: number; warnings?: string[]; usable?: boolean };
  device?: string;
  model?: string;
  notice?: string;
};

const cleanBaseUrl = (value: string) => value.trim().replace(/\/+$/, '');

async function fetchWithTimeout(url: string, init: RequestInit = {}, timeoutMs = 10000) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(url, { ...init, signal: controller.signal });
  } finally {
    clearTimeout(timer);
  }
}

// Expo SDK 58 replaces global fetch with expo/fetch by default. That serializer
// cannot stream React Native's { uri, name, type } file parts, so use native XHR
// for this multipart upload and let the platform read the picker URI directly.
function uploadAudioWithNativeXhr(url: string, file: AudioFile, timeoutMs = 180000): Promise<{ status: number; text: string }> {
  return new Promise((resolve, reject) => {
    const request = new XMLHttpRequest();
    request.open('POST', url);
    request.timeout = timeoutMs;
    request.onload = () => resolve({ status: request.status, text: request.responseText });
    request.onerror = () => reject(new Error('Could not reach the laptop. Check the address, Wi-Fi, and backend server.'));
    request.ontimeout = () => {
      const error = new Error('Analysis timed out. Try a shorter recording or check the laptop.');
      error.name = 'AbortError';
      reject(error);
    };
    request.onabort = () => {
      const error = new Error('The audio upload was canceled.');
      error.name = 'AbortError';
      reject(error);
    };

    const body = new FormData();
    body.append('file', {
      uri: file.uri,
      name: file.name,
      type: file.mimeType || (file.name.toLowerCase().endsWith('.flac') ? 'audio/flac' : 'audio/wav'),
    } as unknown as Blob);
    request.send(body);
  });
}

function DotMark({ color = RED, size = 4 }: { color?: string; size?: number }) {
  return (
    <View style={styles.dotMark} accessibilityElementsHidden>
      {Array.from({ length: 9 }, (_, i) => (
        <View key={i} style={{ width: size, height: size, borderRadius: size, backgroundColor: i === 4 ? color : `${color}65` }} />
      ))}
    </View>
  );
}

const RED = '#D71920';

function SignalDots() {
  const heights = [2, 3, 4, 5, 4, 3, 2, 3, 5, 7, 8, 6, 4, 3, 5, 7, 6, 4, 3, 2, 4, 6, 7, 5, 3, 2, 3, 5, 4, 2, 1];
  return (
    <View style={styles.signal} accessibilityLabel="Decorative dotted audio signal">
      {heights.map((height, col) => (
        <View key={col} style={styles.signalColumn}>
          {Array.from({ length: 9 }, (_, row) => {
            const active = Math.abs(row - 4) <= Math.floor(height / 2);
            return <View key={row} style={[styles.signalDot, active ? styles.signalDotActive : null, col === 15 && row === 4 ? styles.signalDotPeak : null]} />;
          })}
        </View>
      ))}
    </View>
  );
}

function statusLabel(status?: string) {
  if (status === 'likely_bonafide') return 'LIKELY BONA FIDE';
  if (status === 'likely_spoof') return 'LIKELY SPOOF';
  if (status === 'review') return 'HUMAN REVIEW';
  if (status === 'insufficient_evidence') return 'NOT ENOUGH SIGNAL';
  return 'ANALYSIS UNAVAILABLE';
}

function AnalysisScan({ fileName }: { fileName: string }) {
  const [pulse] = useState(() => new Animated.Value(0));
  const [sweep] = useState(() => new Animated.Value(0));
  const [bars] = useState(() => Array.from({ length: 23 }, () => new Animated.Value(0.35)));
  const [scanWidth, setScanWidth] = useState(1);
  const barHeights = [18, 27, 15, 35, 23, 42, 28, 50, 34, 23, 44, 30, 52, 26, 38, 19, 31, 45, 24, 36, 16, 28, 20];

  useEffect(() => {
    const pulseLoop = Animated.loop(Animated.sequence([
      Animated.timing(pulse, { toValue: 1, duration: 950, easing: Easing.inOut(Easing.quad), useNativeDriver: true }),
      Animated.timing(pulse, { toValue: 0, duration: 950, easing: Easing.inOut(Easing.quad), useNativeDriver: true }),
    ]));
    const sweepLoop = Animated.loop(Animated.timing(sweep, { toValue: 1, duration: 1900, easing: Easing.linear, useNativeDriver: true }));
    const barLoops = bars.map((bar, index) => Animated.loop(Animated.sequence([
      Animated.delay(index * 22),
      Animated.timing(bar, { toValue: 0.55 + (index % 5) * 0.1, duration: 290 + (index % 4) * 45, easing: Easing.inOut(Easing.quad), useNativeDriver: true }),
      Animated.timing(bar, { toValue: 0.28, duration: 300 + (index % 3) * 50, easing: Easing.inOut(Easing.quad), useNativeDriver: true }),
    ])));

    pulseLoop.start();
    sweepLoop.start();
    barLoops.forEach(animation => animation.start());
    return () => {
      pulseLoop.stop();
      sweepLoop.stop();
      barLoops.forEach(animation => animation.stop());
    };
  }, [bars, pulse, sweep]);

  const haloScale = pulse.interpolate({ inputRange: [0, 1], outputRange: [0.82, 1.28] });
  const haloOpacity = pulse.interpolate({ inputRange: [0, 1], outputRange: [0.42, 0.06] });
  const scanTranslate = sweep.interpolate({ inputRange: [0, 1], outputRange: [-5, scanWidth] });

  return (
    <View style={styles.analysisPanel} accessibilityLiveRegion="polite">
      <View style={styles.analysisPanelHead}>
        <View style={styles.analysisLive}><View style={styles.analysisLiveDot} /><Text style={styles.analysisLiveText}>LAPTOP INFERENCE</Text></View>
        <Text style={styles.analysisElapsed}>RUNNING</Text>
      </View>
      <View style={styles.analysisVisual} onLayout={event => setScanWidth(event.nativeEvent.layout.width)}>
        <View style={styles.analysisOrb}>
          <Animated.View style={[styles.analysisHalo, { opacity: haloOpacity, transform: [{ scale: haloScale }] }]} />
          <View style={styles.analysisCore}><DotMark color="#E6E6E4" size={3} /></View>
        </View>
        <View style={styles.analysisWave}>
          {bars.map((bar, index) => (
            <Animated.View key={index} style={[styles.analysisBar, { height: barHeights[index], backgroundColor: index === 11 ? RED : '#E7E7E5', transform: [{ scaleY: bar }] }]} />
          ))}
          <Animated.View style={[styles.analysisSweep, { transform: [{ translateX: scanTranslate }] }]} />
        </View>
      </View>
      <View style={styles.analysisTextBlock}>
        <Text style={styles.analysisTitle}>Screening audio</Text>
        <Text style={styles.analysisCopy}>Sending the recording to your laptop model and waiting for its result.</Text>
      </View>
      <View style={styles.analysisFoot}>
        <Text style={styles.analysisFile} numberOfLines={1}>{fileName}</Text>
        <Text style={styles.analysisFootNote}>ACTIVITY DISPLAY · FINAL RESULT FROM MODEL</Text>
      </View>
    </View>
  );
}

export default function App() {
  const [serverUrl, setServerUrl] = useState(DEFAULT_SERVER);
  const [draftUrl, setDraftUrl] = useState(DEFAULT_SERVER);
  const [status, setStatus] = useState<ModelStatus | null>(null);
  const [connecting, setConnecting] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [file, setFile] = useState<AudioFile | null>(null);
  const [analysis, setAnalysis] = useState<Analysis | null>(null);
  const [analyzing, setAnalyzing] = useState(false);
  const [connectionError, setConnectionError] = useState('');
  const [resultOpacity] = useState(() => new Animated.Value(0));
  const [resultRise] = useState(() => new Animated.Value(12));

  const endpoint = useMemo(() => cleanBaseUrl(serverUrl), [serverUrl]);

  useEffect(() => {
    if (!analysis || analyzing) return;
    resultOpacity.setValue(0);
    resultRise.setValue(12);
    Animated.parallel([
      Animated.timing(resultOpacity, { toValue: 1, duration: 320, easing: Easing.out(Easing.cubic), useNativeDriver: true }),
      Animated.spring(resultRise, { toValue: 0, damping: 18, stiffness: 150, mass: 0.8, useNativeDriver: true }),
    ]).start();
  }, [analysis, analyzing, resultOpacity, resultRise]);

  const checkConnection = useCallback(async (baseUrl = endpoint) => {
    setConnecting(true);
    setConnectionError('');
    try {
      const response = await fetchWithTimeout(`${cleanBaseUrl(baseUrl)}/api/status`, {}, 8000);
      const body = await response.json();
      if (!response.ok) throw new Error(body.detail || `Server responded with ${response.status}`);
      setStatus(body as ModelStatus);
      if (!body.model_ready) setConnectionError('Backend is reachable, but no model checkpoint is loaded.');
      return true;
    } catch (error) {
      setStatus(null);
      const message = error instanceof Error && error.name === 'AbortError'
        ? 'Connection timed out. Check that the laptop server is running and reachable on this Wi-Fi.'
        : 'Could not reach the laptop. Check the address, Wi-Fi, and backend server.';
      setConnectionError(message);
      return false;
    } finally {
      setConnecting(false);
    }
  }, [endpoint]);

  useEffect(() => {
    let alive = true;
    AsyncStorage.getItem(SERVER_KEY).then(saved => {
      if (!alive) return;
      if (saved) {
        setServerUrl(saved);
        setDraftUrl(saved);
        void checkConnection(saved);
      } else {
        void checkConnection(DEFAULT_SERVER);
      }
    }).catch(() => { void checkConnection(DEFAULT_SERVER); });
    return () => { alive = false; };
  }, [checkConnection]);

  const chooseAudio = async () => {
    try {
      const picked = await DocumentPicker.getDocumentAsync({ type: 'audio/*', copyToCacheDirectory: true, multiple: false });
      if (picked.canceled || !picked.assets?.[0]) return;
      const asset = picked.assets[0];
      if (!/\.(wav|flac)$/i.test(asset.name)) {
        Alert.alert('Unsupported audio', 'Choose a WAV or FLAC recording.');
        return;
      }
      if ((asset.size ?? 0) > MAX_BYTES) {
        Alert.alert('File is too large', 'Choose an audio file smaller than 80 MB.');
        return;
      }
      setFile({ uri: asset.uri, name: asset.name, size: asset.size, mimeType: asset.mimeType });
      setAnalysis(null);
    } catch {
      Alert.alert('Could not open audio', 'The system file picker could not open this audio file.');
    }
  };

  const analyzeAudio = async () => {
    if (!file || !status?.model_ready) return;
    const startedAt = Date.now();
    setAnalyzing(true);
    setAnalysis(null);
    let completedAnalysis: Analysis;
    try {
      const response = await uploadAudioWithNativeXhr(`${endpoint}/api/analyze`, file, 180000);
      let payload: Analysis & { detail?: string };
      try {
        payload = JSON.parse(response.text);
      } catch {
        throw new Error(`Server returned an unreadable response (${response.status}).`);
      }
      if (response.status < 200 || response.status >= 300) throw new Error(payload.detail || `Analysis failed (${response.status}).`);
      completedAnalysis = payload;
    } catch (error) {
      const message = error instanceof Error ? error.message : 'Could not analyze this audio.';
      completedAnalysis = { status: 'error', notice: message };
    }
    const remainingDisplayTime = Math.max(0, MIN_ANALYSIS_DISPLAY_MS - (Date.now() - startedAt));
    if (remainingDisplayTime > 0) await new Promise(resolve => setTimeout(resolve, remainingDisplayTime));
    setAnalysis(completedAnalysis);
    setAnalyzing(false);
  };

  const saveServer = async () => {
    const next = cleanBaseUrl(draftUrl);
    if (!/^https?:\/\//i.test(next)) {
      Alert.alert('Check the address', 'Include http:// and the laptop IP address, for example http://192.168.1.20:8000');
      return;
    }
    setServerUrl(next);
    await AsyncStorage.setItem(SERVER_KEY, next);
    setSettingsOpen(false);
    void checkConnection(next);
  };

  const score = typeof analysis?.score_bonafide === 'number' ? Math.round(analysis.score_bonafide * 100) : null;
  const isError = analysis?.status === 'error';

  return (
    <SafeAreaView style={styles.safe}>
      <StatusBar style="dark" />
      <ScrollView contentContainerStyle={styles.page} keyboardShouldPersistTaps="handled">
        <View style={styles.topbar}>
          <View style={styles.brandLine}>
            <DotMark />
            <View>
              <Text style={styles.brand}>VOICE CHECK</Text>
              <Text style={styles.brandSub}>LOCAL SPOOF SCREENING</Text>
            </View>
          </View>
          <Pressable onPress={() => { setDraftUrl(serverUrl); setSettingsOpen(true); }} style={styles.settingsButton} accessibilityRole="button" accessibilityLabel="Laptop connection settings">
            <Text style={styles.settingsGlyph}>···</Text>
          </Pressable>
        </View>

        <Pressable onPress={() => { setDraftUrl(serverUrl); setSettingsOpen(true); }} style={styles.connectionRow} accessibilityRole="button">
          <View style={[styles.connectionDot, status?.model_ready ? styles.connected : null, connecting ? styles.connecting : null]} />
          <Text style={styles.connectionText}>{connecting ? 'CONNECTING TO LAPTOP' : status?.model_ready ? 'LAPTOP CONNECTED' : 'BACKEND OFFLINE'}</Text>
          <Text style={styles.connectionAddress}>{endpoint.replace(/^https?:\/\//, '')}</Text>
          <Text style={styles.chevron}>↗</Text>
        </Pressable>

        <View style={styles.hero}>
          <Text style={styles.eyebrow}>A SECOND LISTEN</Text>
          <Text style={styles.title}>Can you trust{ '\n' }this voice?</Text>
          <Text style={styles.heroCopy}>Screen a recording for signs of synthetic speech. Your audio is analyzed on your laptop.</Text>
        </View>

        <View style={styles.signalCard}>
          <View style={styles.signalTop}>
            <Text style={styles.signalLabel}>VOICE SIGNAL</Text>
            <View style={styles.liveTag}><View style={styles.liveDot} /><Text style={styles.liveText}>{analyzing ? 'SCANNING' : file ? 'LOADED' : 'STANDBY'}</Text></View>
          </View>
          <SignalDots />
          <View style={styles.signalBottom}>
            <Text style={styles.signalMono}>{file ? file.name.toUpperCase().slice(0, 29) : 'WAITING FOR AUDIO'}</Text>
            <Text style={styles.signalMono}>{file?.size ? `${(file.size / 1048576).toFixed(1)} MB` : '—'}</Text>
          </View>
        </View>

        <View style={styles.sectionHead}>
          <Text style={styles.sectionIndex}>01</Text>
          <Text style={styles.sectionTitle}>Choose a recording</Text>
        </View>
        <Pressable onPress={chooseAudio} disabled={analyzing} style={({ pressed }) => [styles.pickCard, pressed && styles.pressed, analyzing && styles.disabledPickCard]} accessibilityRole="button">
          <View style={styles.plusCircle}><Text style={styles.plus}>+</Text></View>
          <View style={styles.pickCopy}>
            <Text style={styles.pickTitle}>{file ? 'CHANGE AUDIO FILE' : 'SELECT AUDIO FILE'}</Text>
            <Text style={styles.pickSub}>WAV or FLAC · up to 80 MB</Text>
          </View>
          <Text style={styles.pickArrow}>↗</Text>
        </Pressable>

        {file && (
          <View style={styles.fileRow}>
            <View style={styles.fileIcon}><Text style={styles.fileIconText}>{file.name.toLowerCase().endsWith('.flac') ? 'FLAC' : 'WAV'}</Text></View>
            <View style={styles.fileMeta}><Text style={styles.fileName} numberOfLines={1}>{file.name}</Text><Text style={styles.fileReady}>READY FOR LOCAL ANALYSIS</Text></View>
            <Pressable onPress={() => { setFile(null); setAnalysis(null); }} disabled={analyzing} hitSlop={12} accessibilityRole="button" accessibilityLabel="Remove selected file"><Text style={styles.remove}>×</Text></Pressable>
          </View>
        )}

        <Pressable
          onPress={analyzeAudio}
          disabled={!file || !status?.model_ready || analyzing}
          style={({ pressed }) => [styles.analyzeButton, (!file || !status?.model_ready || analyzing) && styles.disabledButton, pressed && styles.pressed]}
          accessibilityRole="button"
        >
          <Text style={styles.analyzeText}>{analyzing ? 'SCREENING IN PROGRESS' : 'ANALYZE RECORDING'}</Text>
          {!analyzing && <Text style={styles.analyzeArrow}>↗</Text>}
        </Pressable>

        {analyzing && file && <AnalysisScan fileName={file.name} />}

        {!status?.model_ready && (
          <View style={styles.noticeRow}>
            <Text style={styles.noticeMark}>!</Text>
            <Text style={styles.noticeCopy}>{connectionError || status?.message || 'Connect to the laptop backend to analyze audio.'}</Text>
          </View>
        )}

        {analysis && (
          <Animated.View style={{ opacity: resultOpacity, transform: [{ translateY: resultRise }] }}>
          <View style={[styles.resultCard, isError && styles.resultError]}>
            <View style={styles.resultHeading}>
              <View style={styles.resultTitleRow}><View style={[styles.resultDot, analysis.status === 'likely_spoof' || isError ? styles.resultDotRed : null]} /><Text style={styles.resultEyebrow}>02 / SCREENING RESULT</Text></View>
              <Text style={styles.resultLabel}>{statusLabel(analysis.status)}</Text>
            </View>
            {score !== null ? (
              <View style={styles.scoreBlock}>
                <Text style={styles.score}>{score}<Text style={styles.scorePercent}>/100</Text></Text>
                <View style={styles.scoreRight}><Text style={styles.scoreName}>BONA FIDE SCORE INDEX</Text><Text style={styles.scoreNote}>Uncalibrated · not a probability</Text></View>
                <View style={styles.scoreTrack}><View style={[styles.scoreFill, { width: `${score}%` }]} /></View>
                <View style={styles.trackLabels}><Text>SPOOF</Text><Text>BONA FIDE</Text></View>
              </View>
            ) : null}
            {typeof analysis.quality?.duration_seconds === 'number' && <View style={styles.resultMeta}><Text style={styles.metaLabel}>DURATION</Text><Text style={styles.metaValue}>{analysis.quality.duration_seconds}s</Text><Text style={styles.metaLabel}>SEGMENTS</Text><Text style={styles.metaValue}>{analysis.segments?.length ?? 0}</Text><Text style={styles.metaLabel}>DEVICE</Text><Text style={styles.metaValue}>{analysis.device?.toUpperCase() ?? '—'}</Text></View>}
            {!!analysis.quality?.warnings?.length && <Text style={styles.resultWarning}>{analysis.quality.warnings.join(' · ')}</Text>}
            {!!analysis.notice && <Text style={styles.resultNotice}>{analysis.notice}</Text>}
          </View>
          </Animated.View>
        )}

        <View style={styles.privacyLine}><Text style={styles.privacyDot}>◇</Text><Text style={styles.privacyText}>PROCESSED BY YOUR LAPTOP · AUDIO NOT RETAINED</Text></View>
        <Text style={styles.disclaimer}>Screening aid only. A model score does not establish authenticity, identity, consent, or intent.</Text>
        <Text style={styles.version}>VOICE CHECK  /  PROTOTYPE 01  /  BUILD 02</Text>
      </ScrollView>

      <Modal visible={settingsOpen} transparent animationType="slide" onRequestClose={() => setSettingsOpen(false)}>
        <View style={styles.modalShade}>
          <KeyboardAvoidingView style={styles.modalAlign} behavior={Platform.OS === 'ios' ? 'padding' : undefined}>
            <View style={styles.sheet}>
              <View style={styles.sheetHandle} />
              <View style={styles.sheetTop}><Text style={styles.sheetEyebrow}>CONNECTION</Text><Pressable onPress={() => setSettingsOpen(false)} accessibilityRole="button"><Text style={styles.close}>×</Text></Pressable></View>
              <Text style={styles.sheetTitle}>Your laptop, on this network.</Text>
              <Text style={styles.sheetCopy}>Enter the laptop’s Wi-Fi address. Keep the phone and laptop on the same network.</Text>
              <Text style={styles.inputLabel}>BACKEND ADDRESS</Text>
              <TextInput value={draftUrl} onChangeText={setDraftUrl} autoCapitalize="none" autoCorrect={false} keyboardType="url" placeholder="http://192.168.1.20:8000" placeholderTextColor="#858585" style={styles.input} selectTextOnFocus />
              {!!connectionError && <Text style={styles.connectionError}>{connectionError}</Text>}
              <Pressable onPress={saveServer} style={({ pressed }) => [styles.saveButton, pressed && styles.pressed]}><Text style={styles.saveText}>SAVE & CONNECT</Text><Text style={styles.saveArrow}>↗</Text></Pressable>
              <Pressable onPress={() => void checkConnection(draftUrl)} style={styles.testLink}><Text style={styles.testText}>{connecting ? 'CHECKING…' : 'CHECK CONNECTION'}</Text></Pressable>
              <Text style={styles.sheetFoot}>The audio travels to the laptop for local model screening.</Text>
            </View>
          </KeyboardAvoidingView>
        </View>
      </Modal>
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  safe: { flex: 1, backgroundColor: '#F2F2F0' },
  page: { paddingHorizontal: 22, paddingTop: 8, paddingBottom: 40 },
  topbar: { flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between', marginBottom: 20 },
  brandLine: { flexDirection: 'row', alignItems: 'center', gap: 11 },
  dotMark: { width: 24, height: 24, flexDirection: 'row', flexWrap: 'wrap', alignContent: 'center', justifyContent: 'center', gap: 3 },
  brand: { color: '#111111', fontSize: 15, letterSpacing: 1.2, fontWeight: '900' },
  brandSub: { color: '#686868', fontSize: 8, letterSpacing: 1.15, marginTop: 3, fontWeight: '600' },
  settingsButton: { width: 40, height: 40, borderRadius: 20, borderWidth: 1, borderColor: '#D7D7D4', alignItems: 'center', justifyContent: 'center' },
  settingsGlyph: { color: '#191919', fontSize: 22, fontWeight: '800', letterSpacing: 1, lineHeight: 18, marginTop: -10 },
  connectionRow: { flexDirection: 'row', alignItems: 'center', minHeight: 38, borderTopWidth: 1, borderBottomWidth: 1, borderColor: '#D9D9D6', gap: 8 },
  connectionDot: { width: 7, height: 7, borderRadius: 4, backgroundColor: '#999999' },
  connected: { backgroundColor: '#3F7E68' }, connecting: { backgroundColor: '#D99A29' },
  connectionText: { color: '#292929', fontSize: 9, letterSpacing: 0.8, fontWeight: '800' },
  connectionAddress: { color: '#858581', fontSize: 9, marginLeft: 'auto', maxWidth: '45%' },
  chevron: { color: RED, fontSize: 13, fontWeight: '700', marginLeft: 2 },
  hero: { paddingTop: 30, paddingBottom: 20 },
  eyebrow: { color: RED, fontSize: 10, letterSpacing: 2.1, fontWeight: '800', marginBottom: 9 },
  title: { color: '#101010', fontSize: 39, lineHeight: 42, letterSpacing: -1.4, fontWeight: '800' },
  heroCopy: { color: '#636360', fontSize: 13, lineHeight: 19, marginTop: 12, maxWidth: 330 },
  signalCard: { backgroundColor: '#101010', borderRadius: 5, padding: 16, marginBottom: 26, overflow: 'hidden' },
  signalTop: { flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center' },
  signalLabel: { color: '#AFAFAF', fontSize: 9, letterSpacing: 1.3, fontWeight: '700' },
  liveTag: { flexDirection: 'row', alignItems: 'center', gap: 6 }, liveDot: { width: 5, height: 5, borderRadius: 3, backgroundColor: RED }, liveText: { color: '#EFEFED', fontSize: 8, letterSpacing: 1, fontWeight: '700' },
  signal: { height: 91, flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center', paddingHorizontal: 1, marginTop: 10, marginBottom: 8 },
  signalColumn: { height: 72, justifyContent: 'center', alignItems: 'center', gap: 5 },
  signalDot: { width: 3, height: 3, borderRadius: 2, backgroundColor: '#363636' }, signalDotActive: { backgroundColor: '#E8E8E6' }, signalDotPeak: { backgroundColor: RED, width: 5, height: 5, borderRadius: 3 },
  signalBottom: { borderTopWidth: 1, borderColor: '#373737', paddingTop: 10, flexDirection: 'row', justifyContent: 'space-between' },
  signalMono: { color: '#A2A2A0', fontSize: 8, letterSpacing: 0.6, fontWeight: '600', maxWidth: '78%' },
  sectionHead: { flexDirection: 'row', alignItems: 'center', gap: 9, marginBottom: 10 },
  sectionIndex: { color: RED, fontSize: 9, fontWeight: '800', letterSpacing: 1 }, sectionTitle: { color: '#202020', fontSize: 14, fontWeight: '700' },
  pickCard: { backgroundColor: '#FAFAF8', borderWidth: 1, borderColor: '#D7D7D3', borderRadius: 4, minHeight: 78, paddingHorizontal: 14, flexDirection: 'row', alignItems: 'center', gap: 12 }, disabledPickCard: { opacity: 0.55 },
  pressed: { opacity: 0.75 },
  plusCircle: { width: 36, height: 36, borderRadius: 18, backgroundColor: '#EBEBE8', alignItems: 'center', justifyContent: 'center' }, plus: { color: '#171717', fontSize: 24, lineHeight: 27, fontWeight: '300' },
  pickCopy: { flex: 1 }, pickTitle: { color: '#111111', fontSize: 11, letterSpacing: 0.7, fontWeight: '800' }, pickSub: { color: '#777774', fontSize: 10, marginTop: 5 }, pickArrow: { color: RED, fontSize: 17, fontWeight: '700' },
  fileRow: { marginTop: 8, padding: 11, backgroundColor: '#E8E8E5', flexDirection: 'row', alignItems: 'center', gap: 10, borderRadius: 3 },
  fileIcon: { width: 32, height: 32, backgroundColor: '#F8F8F6', alignItems: 'center', justifyContent: 'center' }, fileIconText: { color: '#343434', fontSize: 8, fontWeight: '800' }, fileMeta: { flex: 1 }, fileName: { color: '#242424', fontSize: 11, fontWeight: '700' }, fileReady: { color: '#64766F', fontSize: 8, letterSpacing: 0.6, marginTop: 4 }, remove: { color: '#777777', fontSize: 22, paddingHorizontal: 4 },
  analyzeButton: { marginTop: 12, height: 54, paddingHorizontal: 16, borderRadius: 3, backgroundColor: '#111111', alignItems: 'center', justifyContent: 'center', flexDirection: 'row' }, disabledButton: { backgroundColor: '#A7A7A3' }, analyzeText: { color: '#FFFFFF', fontSize: 11, letterSpacing: 1.2, fontWeight: '800' }, analyzeArrow: { color: '#FFFFFF', fontSize: 17, position: 'absolute', right: 16, fontWeight: '700' },
  analysisPanel: { marginTop: 12, padding: 16, backgroundColor: '#111111', borderRadius: 5, overflow: 'hidden' },
  analysisPanelHead: { flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between' },
  analysisLive: { flexDirection: 'row', alignItems: 'center', gap: 7 }, analysisLiveDot: { width: 6, height: 6, borderRadius: 3, backgroundColor: RED }, analysisLiveText: { color: '#F1F1EF', fontSize: 8, letterSpacing: 1.15, fontWeight: '800' }, analysisElapsed: { color: '#90908D', fontSize: 8, letterSpacing: 1, fontWeight: '700' },
  analysisVisual: { height: 104, flexDirection: 'row', alignItems: 'center', gap: 14, borderBottomWidth: 1, borderColor: '#323230', marginTop: 4, paddingBottom: 8, overflow: 'hidden' },
  analysisOrb: { width: 58, height: 58, alignItems: 'center', justifyContent: 'center' }, analysisHalo: { position: 'absolute', width: 42, height: 42, borderRadius: 22, borderWidth: 1, borderColor: RED }, analysisCore: { width: 30, height: 30, borderRadius: 15, backgroundColor: '#252523', alignItems: 'center', justifyContent: 'center', borderWidth: 1, borderColor: '#575753' },
  analysisWave: { flex: 1, height: 72, flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between', overflow: 'hidden', position: 'relative' }, analysisBar: { width: 2, borderRadius: 2, opacity: 0.82 }, analysisSweep: { position: 'absolute', top: 4, bottom: 4, width: 2, backgroundColor: RED, opacity: 0.9, shadowColor: RED, shadowOpacity: 0.7, shadowRadius: 5 },
  analysisTextBlock: { paddingTop: 13 }, analysisTitle: { color: '#F5F5F3', fontSize: 17, fontWeight: '800', letterSpacing: -0.2 }, analysisCopy: { color: '#A4A4A0', fontSize: 10, lineHeight: 15, marginTop: 4 },
  analysisFoot: { flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between', borderTopWidth: 1, borderColor: '#323230', paddingTop: 10, marginTop: 12, gap: 10 }, analysisFile: { color: '#D9D9D6', fontSize: 8, fontWeight: '700', flex: 1 }, analysisFootNote: { color: '#777773', fontSize: 6, letterSpacing: 0.45, textAlign: 'right' },
  noticeRow: { flexDirection: 'row', alignItems: 'flex-start', gap: 9, paddingVertical: 13 }, noticeMark: { color: RED, fontSize: 12, fontWeight: '900' }, noticeCopy: { color: '#686865', flex: 1, fontSize: 11, lineHeight: 16 },
  resultCard: { marginTop: 22, backgroundColor: '#FAFAF8', borderWidth: 1, borderColor: '#D7D7D3', borderRadius: 4, padding: 16 }, resultError: { borderColor: '#D8BDBA' },
  resultHeading: { borderBottomWidth: 1, borderColor: '#E3E3DF', paddingBottom: 13 }, resultTitleRow: { flexDirection: 'row', alignItems: 'center', gap: 7 }, resultDot: { width: 6, height: 6, borderRadius: 3, backgroundColor: '#557C6C' }, resultDotRed: { backgroundColor: RED }, resultEyebrow: { color: '#777773', fontSize: 8, letterSpacing: 1.2, fontWeight: '700' }, resultLabel: { color: '#111111', fontSize: 19, fontWeight: '800', marginTop: 8, letterSpacing: -0.2 },
  scoreBlock: { flexDirection: 'row', alignItems: 'center', flexWrap: 'wrap', paddingVertical: 15 }, score: { color: '#111111', fontSize: 44, fontWeight: '700', letterSpacing: -2 }, scorePercent: { fontSize: 16, fontWeight: '600', color: '#6F6F6B', letterSpacing: -0.2 }, scoreRight: { marginLeft: 12 }, scoreName: { color: '#282826', fontSize: 9, fontWeight: '800', letterSpacing: 0.5 }, scoreNote: { color: '#777773', fontSize: 9, marginTop: 4 }, scoreTrack: { marginTop: 5, width: '100%', height: 3, backgroundColor: '#E5E5E1' }, scoreFill: { height: 3, backgroundColor: RED }, trackLabels: { width: '100%', marginTop: 6, flexDirection: 'row', justifyContent: 'space-between' }, trackLabelsText: { fontSize: 8 },
  resultMeta: { borderTopWidth: 1, borderColor: '#E3E3DF', paddingTop: 11, flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between' }, metaLabel: { color: '#888884', fontSize: 7, letterSpacing: 0.6, fontWeight: '700' }, metaValue: { color: '#292927', fontSize: 9, fontWeight: '700', marginLeft: -9 },
  resultWarning: { color: RED, fontSize: 10, lineHeight: 15, marginTop: 12 }, resultNotice: { color: '#73736F', fontSize: 10, lineHeight: 15, marginTop: 12 },
  privacyLine: { flexDirection: 'row', alignItems: 'center', justifyContent: 'center', gap: 7, marginTop: 24 }, privacyDot: { color: '#54806D', fontSize: 12 }, privacyText: { color: '#777773', fontSize: 8, letterSpacing: 0.75, fontWeight: '700' }, disclaimer: { color: '#8A8A85', fontSize: 9, lineHeight: 14, textAlign: 'center', paddingHorizontal: 18, marginTop: 10 }, version: { color: '#A3A39E', fontSize: 8, letterSpacing: 1.1, textAlign: 'center', marginTop: 22 },
  modalShade: { flex: 1, justifyContent: 'flex-end', backgroundColor: 'rgba(0,0,0,0.48)' }, modalAlign: { width: '100%' }, sheet: { backgroundColor: '#F4F4F2', paddingHorizontal: 23, paddingTop: 12, paddingBottom: 30, borderTopLeftRadius: 18, borderTopRightRadius: 18 }, sheetHandle: { alignSelf: 'center', width: 34, height: 4, borderRadius: 2, backgroundColor: '#C5C5C1', marginBottom: 18 }, sheetTop: { flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between' }, sheetEyebrow: { color: RED, fontSize: 9, letterSpacing: 1.5, fontWeight: '800' }, close: { color: '#30302E', fontSize: 26, lineHeight: 28 }, sheetTitle: { color: '#111111', fontSize: 24, fontWeight: '800', letterSpacing: -0.5, marginTop: 10 }, sheetCopy: { color: '#686865', fontSize: 12, lineHeight: 18, marginTop: 7, maxWidth: 320 }, inputLabel: { color: '#777773', fontSize: 8, fontWeight: '800', letterSpacing: 1, marginTop: 23, marginBottom: 7 }, input: { height: 49, borderWidth: 1, borderColor: '#C9C9C5', borderRadius: 3, backgroundColor: '#FAFAF8', paddingHorizontal: 12, color: '#161616', fontSize: 13 }, connectionError: { color: RED, fontSize: 10, lineHeight: 15, marginTop: 7 }, saveButton: { marginTop: 14, height: 51, paddingHorizontal: 15, backgroundColor: '#111111', alignItems: 'center', justifyContent: 'center', flexDirection: 'row' }, saveText: { color: '#FFFFFF', fontSize: 10, fontWeight: '800', letterSpacing: 1 }, saveArrow: { position: 'absolute', right: 16, color: '#FFFFFF', fontSize: 17, fontWeight: '700' }, testLink: { alignSelf: 'center', paddingVertical: 13 }, testText: { color: '#555551', fontSize: 9, fontWeight: '800', letterSpacing: 1 }, sheetFoot: { color: '#8B8B86', fontSize: 9, lineHeight: 14, textAlign: 'center', marginTop: 3 },
});
