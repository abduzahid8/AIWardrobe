import React from 'react';
import { StyleSheet, TouchableOpacity, View } from 'react-native';
import { Ionicons } from '@expo/vector-icons';
import { useTranslation } from 'react-i18next';
import { ScaledText } from './ui/ScaledText';

export interface OutfitStylistNotesProps {
  testID?: string;
  summary?: string;
  whyItFlattersYou?: string;
  colorStory?: string;
  silhouetteFormula?: string;
  tips?: string[];
  expanded: boolean;
  onToggle: () => void;
}

const cleanText = (value: unknown): string =>
  typeof value === 'string' ? value.trim() : '';

export const OutfitStylistNotes: React.FC<OutfitStylistNotesProps> = ({
  testID,
  summary,
  whyItFlattersYou,
  colorStory,
  silhouetteFormula,
  tips,
  expanded,
  onToggle,
}) => {
  const { t } = useTranslation();

  const cleanSummary = cleanText(summary);
  const cleanWhy = cleanText(whyItFlattersYou);
  const cleanColor = cleanText(colorStory);
  const cleanSilhouette = cleanText(silhouetteFormula);
  const cleanTips = Array.isArray(tips)
    ? tips.map(cleanText).filter(Boolean)
    : [];

  if (!cleanSummary && !cleanWhy && !cleanColor && !cleanSilhouette && cleanTips.length === 0) {
    return null;
  }

  const detailRows: Array<{ label: string; value: string }> = [];
  if (cleanWhy) {
    detailRows.push({
      label: t('outfitMaker.whyItFlattersYou', 'Why it flatters you'),
      value: cleanWhy,
    });
  }
  if (cleanColor) {
    detailRows.push({
      label: t('outfitMaker.colorStoryLabel', 'Palette'),
      value: cleanColor,
    });
  }
  if (cleanSilhouette) {
    detailRows.push({
      label: t('outfitMaker.silhouetteLabel', 'Silhouette'),
      value: cleanSilhouette,
    });
  }

  return (
    <View testID={testID} style={styles.container}>
      <TouchableOpacity
        onPress={onToggle}
        activeOpacity={0.75}
        style={styles.header}
        accessibilityRole="button"
        accessibilityState={{ expanded }}
        accessibilityLabel={t('outfitMaker.stylistNotesToggle', 'Why this works')}
      >
        <View style={styles.headerLeft}>
          <Ionicons name="sparkles-outline" size={14} color="#111111" />
          <ScaledText style={styles.headerTitle}>
            {t('outfitMaker.stylistNotesToggle', 'Why this works')}
          </ScaledText>
        </View>
        <Ionicons
          name={expanded ? 'chevron-up' : 'chevron-down'}
          size={15}
          color="#71717A"
        />
      </TouchableOpacity>

      {expanded ? (
        <View style={styles.expandedBody}>
          {cleanSummary ? (
            <ScaledText style={styles.summaryFull}>{cleanSummary}</ScaledText>
          ) : null}

          {detailRows.map((row) => (
            <View key={row.label} style={styles.detailRow}>
              <ScaledText style={styles.detailLabel}>{row.label}</ScaledText>
              <ScaledText style={styles.detailValue}>{row.value}</ScaledText>
            </View>
          ))}

          {cleanTips.length > 0 ? (
            <View style={styles.detailRow}>
              <ScaledText style={styles.detailLabel}>
                {t('outfitMaker.tipsLabel', 'Styling tips')}
              </ScaledText>
              <View style={styles.tipsList}>
                {cleanTips.map((tip, index) => (
                  <View key={`${index}-${tip.slice(0, 20)}`} style={styles.tipItem}>
                    <ScaledText style={styles.tipBullet}>•</ScaledText>
                    <ScaledText style={styles.detailValue}>{tip}</ScaledText>
                  </View>
                ))}
              </View>
            </View>
          ) : null}
        </View>
      ) : null}
    </View>
  );
};

const styles = StyleSheet.create({
  container: {
    borderTopWidth: StyleSheet.hairlineWidth,
    borderTopColor: 'rgba(17, 17, 17, 0.08)',
    paddingTop: 12,
    paddingBottom: 4,
    gap: 10,
  },
  header: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: 8,
  },
  headerLeft: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 7,
    flex: 1,
  },
  headerTitle: {
    fontSize: 13.5,
    fontWeight: '600',
    letterSpacing: -0.1,
    color: '#111111',
  },
  summaryPreview: {
    fontSize: 13,
    lineHeight: 18,
    color: '#52525B',
  },
  expandedBody: {
    gap: 10,
    paddingTop: 2,
  },
  summaryFull: {
    fontSize: 13.5,
    lineHeight: 20,
    color: '#27272A',
  },
  detailRow: {
    gap: 3,
    paddingTop: 9,
    borderTopWidth: StyleSheet.hairlineWidth,
    borderTopColor: 'rgba(17, 17, 17, 0.07)',
  },
  detailLabel: {
    fontSize: 10,
    fontWeight: '700',
    letterSpacing: 0.8,
    textTransform: 'uppercase',
    color: '#71717A',
  },
  detailValue: {
    fontSize: 13.5,
    lineHeight: 19,
    color: '#27272A',
    flex: 1,
  },
  tipsList: {
    gap: 4,
  },
  tipItem: {
    flexDirection: 'row',
    alignItems: 'flex-start',
    gap: 6,
  },
  tipBullet: {
    fontSize: 13,
    lineHeight: 19,
    color: '#111111',
    fontWeight: '600',
  },
});

export default OutfitStylistNotes;
