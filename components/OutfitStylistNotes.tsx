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
          <Ionicons name="sparkles-outline" size={15} color="#173A65" />
          <ScaledText style={styles.headerTitle}>
            {t('outfitMaker.stylistNotesToggle', 'Why this works')}
          </ScaledText>
        </View>
        <Ionicons
          name={expanded ? 'chevron-up' : 'chevron-down'}
          size={16}
          color="#475569"
        />
      </TouchableOpacity>

      {!expanded && cleanSummary ? (
        <ScaledText style={styles.summaryPreview} numberOfLines={2}>
          {cleanSummary}
        </ScaledText>
      ) : null}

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
    backgroundColor: '#F6F8FC',
    borderRadius: 14,
    borderWidth: 1,
    borderColor: 'rgba(15, 23, 42, 0.06)',
    padding: 11,
    gap: 8,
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
    gap: 6,
    flex: 1,
  },
  headerTitle: {
    fontSize: 13,
    fontWeight: '700',
    color: '#0A1931',
  },
  summaryPreview: {
    fontSize: 13,
    lineHeight: 18,
    color: '#475569',
  },
  expandedBody: {
    gap: 10,
  },
  summaryFull: {
    fontSize: 13,
    lineHeight: 19,
    color: '#1E293B',
  },
  detailRow: {
    gap: 3,
    paddingTop: 8,
    borderTopWidth: StyleSheet.hairlineWidth,
    borderTopColor: 'rgba(15, 23, 42, 0.08)',
  },
  detailLabel: {
    fontSize: 11,
    fontWeight: '700',
    letterSpacing: 0.2,
    color: '#58734E',
  },
  detailValue: {
    fontSize: 13,
    lineHeight: 18,
    color: '#334155',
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
    lineHeight: 18,
    color: '#58734E',
    fontWeight: '700',
  },
});

export default OutfitStylistNotes;
