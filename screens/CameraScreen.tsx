/**
 * CameraScreen - Native-like camera with Photo/Video toggle
 * Opens actual camera with mode switch at bottom
 */

import React, { useState, useRef, useEffect } from 'react';
import { View, TouchableOpacity, StyleSheet, StatusBar, Alert,  } from 'react-native'
import { ScaledText } from '../components/ui/ScaledText';
import { SafeAreaView } from 'react-native-safe-area-context';
import { CameraView, CameraType, useCameraPermissions, useMicrophonePermissions } from 'expo-camera';
import { Ionicons } from '@expo/vector-icons';
import { useAppNavigation } from '../hooks/useAppNavigation';
import { useRoute, type RouteProp } from '@react-navigation/native';
import type { RootStackParamList } from '../navigation/types';
import * as Haptics from 'expo-haptics';
import * as MediaLibrary from 'expo-media-library';
import * as ImagePicker from 'expo-image-picker';
import Animated, { FadeIn, useAnimatedStyle, useSharedValue, withSpring } from 'react-native-reanimated';
import { useTranslation } from 'react-i18next';



type CameraMode = 'photo' | 'video';

const CameraScreen = () => {
    const { t } = useTranslation();
    const navigation = useAppNavigation();
    const route = useRoute<RouteProp<RootStackParamList, 'Camera'>>();
    const cameraRef = useRef<CameraView>(null);

    const [cameraPermission, requestCameraPermission] = useCameraPermissions();
    const [micPermission, requestMicPermission] = useMicrophonePermissions();
    const [mediaPermission, requestMediaPermission] = MediaLibrary.usePermissions();

    const [facing, setFacing] = useState<CameraType>('back');
    const [mode, setMode] = useState<CameraMode>(() =>
        route.params?.initialMode === 'video' ? 'video' : 'photo'
    );
    const [isRecording, setIsRecording] = useState(false);
    const [recordingSeconds, setRecordingSeconds] = useState(0);
    const [flash, setFlash] = useState(false);

    const recordScale = useSharedValue(1);

    // Track elapsed recording seconds via effect so startRecording stays isolated.
    useEffect(() => {
        if (!isRecording) {
            setRecordingSeconds(0);
            return;
        }
        const interval = setInterval(() => {
            setRecordingSeconds((prev) => (prev < 60 ? prev + 1 : 60));
        }, 1000);
        return () => clearInterval(interval);
    }, [isRecording]);

    const formatTimer = (totalSeconds: number) => {
        const mins = Math.floor(totalSeconds / 60);
        const secs = totalSeconds % 60;
        return `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;
    };

    // Request permissions on mount
    useEffect(() => {
        requestCameraPermission();
        requestMediaPermission();
    }, []);

    const toggleCameraFacing = () => {
        Haptics.impactAsync(Haptics.ImpactFeedbackStyle.Light);
        setFacing(current => (current === 'back' ? 'front' : 'back'));
    };

    const toggleFlash = () => {
        Haptics.impactAsync(Haptics.ImpactFeedbackStyle.Light);
        setFlash(!flash);
    };

    const takePhoto = async () => {
        if (!cameraRef.current) return;

        Haptics.impactAsync(Haptics.ImpactFeedbackStyle.Medium);

        try {
            const photo = await cameraRef.current.takePictureAsync({
                quality: 1,
                skipProcessing: false,
            });

            if (photo?.uri) {
                if (mediaPermission?.granted) {
                    try {
                        await MediaLibrary.saveToLibraryAsync(photo.uri);
                        Alert.alert(t('cameraScreen.photoSaved'), t('cameraScreen.photoSavedGallery'));
                    } catch {
                        // The captured file remains available for analysis if gallery storage fails.
                    }
                }
                // Navigate to WardrobeVideo to analyze
                navigation.navigate('WardrobeVideo', { imageUri: photo.uri });
            }
        } catch (error) {
            console.error('Error taking photo:', error);
            Alert.alert(t('common.error'), t('cameraScreen.failedTakePhoto'));
        }
    };

    const startRecording = async () => {
        if (!cameraRef.current || isRecording) return;

        Haptics.impactAsync(Haptics.ImpactFeedbackStyle.Heavy);
        setIsRecording(true);
        recordScale.value = withSpring(1.2);

        try {
            // Only request microphone permission when recording video.
            // This avoids prompting users unnecessarily when they only take photos.
            if (!micPermission?.granted) {
                const perm = await requestMicPermission();
                if (!perm?.granted) {
                    Alert.alert(t('common.error'), t('camera.permissionNeeded'));
                    return;
                }
            }

            const video = await cameraRef.current.recordAsync({
                maxDuration: 60,
            });

            if (video?.uri) {
                if (mediaPermission?.granted) {
                    try {
                        await MediaLibrary.saveToLibraryAsync(video.uri);
                    } catch {
                        // Gallery storage is optional; analysis uses the captured local file.
                    }
                }
                // Navigate to WardrobeVideo immediately to analyze
                navigation.navigate('WardrobeVideo', { videoUri: video.uri });
            }
        } catch (error) {
            console.error('Error recording video:', error);
            Alert.alert(
                t('common.error'),
                t('camera.failedRecordVideo', { defaultValue: 'Failed to record video. Please try again.' })
            );
        } finally {
            setIsRecording(false);
            recordScale.value = withSpring(1);
        }
    };

    const stopRecording = () => {
        if (!cameraRef.current || !isRecording) return;
        Haptics.impactAsync(Haptics.ImpactFeedbackStyle.Medium);
        cameraRef.current.stopRecording();
    };

    const handleCapture = () => {
        if (mode === 'photo') {
            takePhoto();
        } else {
            if (isRecording) {
                stopRecording();
            } else {
                startRecording();
            }
        }
    };

    const pickFromGallery = async () => {
        Haptics.impactAsync(Haptics.ImpactFeedbackStyle.Light);

        try {
            // Always allow both images and videos
            const result = await ImagePicker.launchImageLibraryAsync({
                mediaTypes: ['images', 'videos'],
                allowsEditing: false,
                quality: 1,
                shouldDownloadFromNetwork: true,
                ...(ImagePicker.VideoExportPreset?.H264_1280x720 !== undefined
                    ? { videoExportPreset: ImagePicker.VideoExportPreset.H264_1280x720 }
                    : {}),
            });

            if (!result.canceled && result.assets[0]) {
                const asset = result.assets[0];
                if (asset.type === 'video') {
                    const durationMs =
                        typeof asset.duration === 'number' && asset.duration > 0 ? asset.duration : undefined;
                    navigation.navigate('WardrobeVideo', {
                        videoUri: asset.uri,
                        ...(durationMs ? { durationMs } : {}),
                    });
                } else {
                    navigation.navigate('WardrobeVideo', { imageUri: asset.uri });
                }
            }
        } catch (error) {
            console.error('Error picking from gallery:', error);
            Alert.alert(t('common.error'), t('cameraScreen.failedPickGallery'));
        }
    };

    const recordButtonStyle = useAnimatedStyle(() => ({
        transform: [{ scale: recordScale.value }],
    }));

    // Permission screen
    if (!cameraPermission?.granted) {
        return (
            <View style={styles.permissionContainer}>
                <Ionicons name="camera-outline" size={64} color="#666" />
                <ScaledText style={styles.permissionText}>{t('camera.permissionNeeded')}</ScaledText>
                <TouchableOpacity style={styles.permissionButton} onPress={requestCameraPermission}>
                    <ScaledText style={styles.permissionButtonText}>{t('camera.grantAccess')}</ScaledText>
                </TouchableOpacity>
            </View>
        );
    }

    return (
        <View style={styles.container}>
            <StatusBar barStyle="light-content" />

            {/* Camera View */}
            <CameraView
                ref={cameraRef}
                style={styles.camera}
                mode={mode === 'video' ? 'video' : 'picture'}
                videoQuality="720p"
                facing={facing}
                flash={flash ? 'on' : 'off'}
            >
                {/* Top Controls */}
                <SafeAreaView style={styles.topControls}>
                    <TouchableOpacity style={styles.controlButton} onPress={() => navigation.goBack()}>
                        <Ionicons name="close" size={28} color="#fff" />
                    </TouchableOpacity>

                    <TouchableOpacity style={styles.controlButton} onPress={toggleFlash}>
                        <Ionicons name={flash ? "flash" : "flash-off"} size={24} color="#fff" />
                    </TouchableOpacity>
                </SafeAreaView>

                {/* Recording Indicator */}
                {isRecording ? (
                    <Animated.View entering={FadeIn} style={styles.recordingIndicator}>
                        <View style={styles.recordingDot} />
                        <ScaledText style={styles.recordingText}>
                            {`${t('camera.recording')} ${formatTimer(recordingSeconds)} / 01:00`}
                        </ScaledText>
                    </Animated.View>
                ) : mode === 'video' ? (
                    <Animated.View entering={FadeIn} style={styles.hintPill}>
                        <Ionicons name="videocam-outline" size={14} color="#fff" style={{ marginRight: 6 }} />
                        <ScaledText style={styles.hintText}>
                            {t('camera.panSlowlyHint', { defaultValue: 'Pan slowly across your closet for best results' })}
                        </ScaledText>
                    </Animated.View>
                ) : null}

                {/* Bottom Controls */}
                <View style={styles.bottomControls}>
                    {/* Mode Toggle - Photo / Video */}
                    <View style={styles.modeToggle}>
                        <TouchableOpacity
                            style={[styles.modeButton, mode === 'photo' && styles.modeButtonActive]}
                            disabled={isRecording}
                            onPress={() => {
                                Haptics.impactAsync(Haptics.ImpactFeedbackStyle.Light);
                                setMode('photo');
                            }}
                        >
                            <ScaledText style={[styles.modeText, mode === 'photo' && styles.modeTextActive]}>{t('camera.photo')}</ScaledText>
                        </TouchableOpacity>
                        <TouchableOpacity
                            style={[styles.modeButton, mode === 'video' && styles.modeButtonActive]}
                            disabled={isRecording}
                            onPress={() => {
                                Haptics.impactAsync(Haptics.ImpactFeedbackStyle.Light);
                                setMode('video');
                            }}
                        >
                            <ScaledText style={[styles.modeText, mode === 'video' && styles.modeTextActive]}>{t('camera.video')}</ScaledText>
                        </TouchableOpacity>
                    </View>

                    {/* Capture Controls */}
                    <View style={styles.captureRow}>
                        {/* Gallery Button */}
                        <TouchableOpacity style={styles.galleryButton} onPress={pickFromGallery} disabled={isRecording}>
                            <Ionicons name="images-outline" size={28} color="#fff" />
                        </TouchableOpacity>

                        {/* Capture Button */}
                        <TouchableOpacity
                            style={styles.captureButtonOuter}
                            onPress={handleCapture}
                            activeOpacity={0.7}
                        >
                            <Animated.View style={[
                                styles.captureButtonInner,
                                mode === 'video' && styles.captureButtonVideo,
                                isRecording && styles.captureButtonRecording,
                                recordButtonStyle,
                            ]} />
                        </TouchableOpacity>

                        {/* Flip Camera */}
                        <TouchableOpacity style={styles.flipButton} onPress={toggleCameraFacing} disabled={isRecording}>
                            <Ionicons name="camera-reverse-outline" size={28} color="#fff" />
                        </TouchableOpacity>
                    </View>
                </View>
            </CameraView>
        </View>
    );
};

const styles = StyleSheet.create({
    container: {
        flex: 1,
        backgroundColor: '#0A1931',
    },
    camera: {
        flex: 1,
    },

    // Permission
    permissionContainer: {
        flex: 1,
        backgroundColor: '#0A1931',
        alignItems: 'center',
        justifyContent: 'center',
    },
    permissionText: {
        color: '#fff',
        fontSize: 18,
        marginTop: 16,
        marginBottom: 24,
    },
    permissionButton: {
        backgroundColor: '#fff',
        paddingHorizontal: 32,
        paddingVertical: 14,
        borderRadius: 28,
    },
    permissionButtonText: {
        fontSize: 16,
        fontWeight: '600',
        color: '#0A1931',
    },

    // Top Controls
    topControls: {
        flexDirection: 'row',
        justifyContent: 'space-between',
        paddingHorizontal: 20,
        paddingTop: 50, // Increased to clear status bar/dynamic island
    },
    controlButton: {
        width: 44,
        height: 44,
        borderRadius: 22,
        backgroundColor: 'rgba(0,0,0,0.3)',
        alignItems: 'center',
        justifyContent: 'center',
    },

    // Recording Indicator
    recordingIndicator: {
        position: 'absolute',
        top: 100,
        alignSelf: 'center',
        flexDirection: 'row',
        alignItems: 'center',
        backgroundColor: 'rgba(255,0,0,0.8)',
        paddingHorizontal: 16,
        paddingVertical: 8,
        borderRadius: 20,
    },
    recordingDot: {
        width: 8,
        height: 8,
        borderRadius: 4,
        backgroundColor: '#fff',
        marginRight: 8,
    },
    recordingText: {
        color: '#fff',
        fontWeight: '600',
        fontSize: 14,
    },
    hintPill: {
        position: 'absolute',
        top: 100,
        alignSelf: 'center',
        flexDirection: 'row',
        alignItems: 'center',
        backgroundColor: 'rgba(10,25,49,0.68)',
        paddingHorizontal: 14,
        paddingVertical: 8,
        borderRadius: 18,
    },
    hintText: {
        color: '#fff',
        fontWeight: '500',
        fontSize: 13,
    },

    // Bottom Controls
    bottomControls: {
        position: 'absolute',
        bottom: 0,
        left: 0,
        right: 0,
        paddingBottom: 50,
    },

    // Mode Toggle
    modeToggle: {
        flexDirection: 'row',
        justifyContent: 'center',
        gap: 32,
        marginBottom: 32,
    },
    modeButton: {
        paddingVertical: 8,
        paddingHorizontal: 4,
    },
    modeButtonActive: {
        borderBottomWidth: 2,
        borderBottomColor: '#FFD700',
    },
    modeText: {
        color: 'rgba(255,255,255,0.6)',
        fontSize: 16,
        fontWeight: '500',
    },
    modeTextActive: {
        color: '#FFD700',
    },

    // Capture Row
    captureRow: {
        flexDirection: 'row',
        alignItems: 'center',
        justifyContent: 'space-between',
        paddingHorizontal: 40,
    },
    captureButtonOuter: {
        width: 80,
        height: 80,
        borderRadius: 40,
        borderWidth: 4,
        borderColor: '#fff',
        alignItems: 'center',
        justifyContent: 'center',
    },
    captureButtonInner: {
        width: 64,
        height: 64,
        borderRadius: 32,
        backgroundColor: '#fff',
    },
    captureButtonVideo: {
        backgroundColor: '#FF3B30',
    },
    captureButtonRecording: {
        width: 32,
        height: 32,
        borderRadius: 8,
    },
    flipButton: {
        width: 50,
        height: 50,
        borderRadius: 25,
        backgroundColor: 'rgba(255,255,255,0.2)',
        alignItems: 'center',
        justifyContent: 'center',
    },
    galleryButton: {
        width: 50,
        height: 50,
        borderRadius: 25,
        backgroundColor: 'rgba(255,255,255,0.2)',
        alignItems: 'center',
        justifyContent: 'center',
    },
});

export default CameraScreen;
