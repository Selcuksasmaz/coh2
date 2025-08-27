#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import json
import logging
import pandas as pd
import numpy as np
from datetime import datetime, timedelta, timezone
from collections import defaultdict

from coh2_data_fetcher import COH2DataFetcher

# Logging yapılandırması
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("coh2_stats_builder.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("COH2StatsBuilder")


class COH2StatsBuilder:
    def __init__(self, data_dir="data", stats_dir="stats"):
        """Company of Heroes 2 oyuncu istatistiklerini oluşturan ve işleyen sınıf

        Args:
            data_dir: Maç verilerinin bulunduğu klasör
            stats_dir: İstatistiklerin kaydedileceği klasör
        """
        self.data_dir = data_dir
        self.stats_dir = stats_dir
        self.fetcher = COH2DataFetcher(data_dir)

        # İstatistik klasörünü oluştur
        if not os.path.exists(stats_dir):
            os.makedirs(stats_dir)
            logger.info(f"'{stats_dir}' klasörü oluşturuldu")

    def build_player_stats(self):
        """Tüm maç verilerinden oyuncu istatistiklerini oluşturur

        Returns:
            Oyuncu istatistikleri sözlüğü
        """
        # Oyuncu istatistikleri sözlüğü
        player_stats = {}

        # Veri klasöründeki tüm maç dosyalarını tara
        files = []
        for file in os.listdir(self.data_dir):
            if file.startswith("matches_") and file.endswith(".json"):
                files.append(file)

        # Son 60 günü kullan (daha fazla veri)
        logger.info(f"Toplam {len(files)} maç dosyası bulundu")

        # En son tarihli dosyalardan başlayarak işle (en güncel veriler)
        files.sort(reverse=True)

        # İşlenecek maksimum dosya sayısı (60 gün)
        max_files = min(60, len(files))

        # İşleme sayaçları
        total_matches = 0
        total_players = 0

        # Her dosya için
        for i, file in enumerate(files[:max_files]):
            file_path = os.path.join(self.data_dir, file)

            try:
                # Maçları yükle
                with open(file_path, 'r', encoding='utf-8') as f:
                    matches = json.load(f)

                # Sadece 1v1 ve 2v2 maçlarını filtrele (daha tutarlı veri)
                filtered_matches = self.fetcher.filter_matches(matches, matchtype_ids=[1, 2])

                logger.info(f"İşleniyor: {file} - {len(filtered_matches)} maç")

                # Her maç için
                for match in filtered_matches:
                    # Maç ID, tarih ve harita
                    match_id = match.get('id', 0)
                    match_type = match.get('matchtype_id', 0)
                    map_name = match.get('mapname', 'Unknown')

                    # Tarih alanını bul (farklı alanlar kontrol edilir)
                    match_date = None
                    for date_field in ['date', 'datetime', 'start_time', 'completed_date']:
                        if date_field in match:
                            match_date = match[date_field]
                            break

                    # Tarih bulunamadıysa dosya adından çıkar
                    if not match_date and 'matches_' in file:
                        date_str = file.replace('matches_', '').replace('.json', '')
                        try:
                            match_date = date_str
                        except:
                            pass

                    # Oyuncuları al
                    players = match.get('matchhistoryreportresults', [])
                    if not players:
                        continue

                    # Takım bilgilerini topla
                    team_data = {}  # {team_id: {'players': [], 'winner': False}}

                    for player in players:
                        profile_id = player.get('profile_id')
                        if not profile_id:
                            continue

                        team_id = player.get('teamid')
                        if team_id is None:
                            continue

                        faction_id = player.get('faction_id', player.get('faction', 0))
                        result_type = player.get('resulttype', 0)

                        # Oyuncu ID'sini integer'a çevir
                        try:
                            profile_id = int(profile_id)
                        except:
                            continue

                        # Takım bilgilerini güncelle
                        if team_id not in team_data:
                            team_data[team_id] = {'players': [], 'winner': False}

                        team_data[team_id]['players'].append(profile_id)

                        # Kazanan takımı belirle
                        if result_type == 1:
                            team_data[team_id]['winner'] = True

                        # Bu oyuncu için kayıt oluştur
                        if profile_id not in player_stats:
                            player_stats[profile_id] = {
                                'wins': 0,
                                'losses': 0,
                                'matches': 0,
                                'match_history': [],  # Maç geçmişi (son 20 maç)
                                'last_match_date': match_date,
                                'map_stats': {},  # Harita bazlı istatistikler
                                'match_type_stats': {},  # Maç tipi bazlı istatistikler
                                'factions': {},  # Faction bazlı istatistikler
                                'team_mates': {},  # Takım arkadaşları bazlı istatistikler
                                'opponents': {}  # Rakipler bazlı istatistikler
                            }
                            total_players += 1

                        # Oyuncunun kazanıp kaybettiğini belirle
                        won = team_data[team_id]['winner']

                        # Oyuncu istatistiklerini güncelle
                        if won:
                            player_stats[profile_id]['wins'] += 1
                        else:
                            player_stats[profile_id]['losses'] += 1

                        player_stats[profile_id]['matches'] += 1

                        # Maç geçmişini güncelle (son 20 maç)
                        player_stats[profile_id]['match_history'].append({
                            'match_id': match_id,
                            'date': match_date,
                            'map': map_name,
                            'match_type': match_type,
                            'faction': faction_id,
                            'won': won
                        })

                        # Sadece son 20 maçı tut
                        if len(player_stats[profile_id]['match_history']) > 20:
                            player_stats[profile_id]['match_history'] = player_stats[profile_id]['match_history'][-20:]

                        # Harita bazlı istatistikleri güncelle
                        if map_name not in player_stats[profile_id]['map_stats']:
                            player_stats[profile_id]['map_stats'][map_name] = {'wins': 0, 'losses': 0}

                        if won:
                            player_stats[profile_id]['map_stats'][map_name]['wins'] += 1
                        else:
                            player_stats[profile_id]['map_stats'][map_name]['losses'] += 1

                        # Maç tipi bazlı istatistikleri güncelle
                        if match_type not in player_stats[profile_id]['match_type_stats']:
                            player_stats[profile_id]['match_type_stats'][match_type] = {'wins': 0, 'losses': 0}

                        if won:
                            player_stats[profile_id]['match_type_stats'][match_type]['wins'] += 1
                        else:
                            player_stats[profile_id]['match_type_stats'][match_type]['losses'] += 1

                        # Faction bazlı istatistikleri güncelle
                        if faction_id not in player_stats[profile_id]['factions']:
                            player_stats[profile_id]['factions'][faction_id] = {'wins': 0, 'losses': 0}

                        if won:
                            player_stats[profile_id]['factions'][faction_id]['wins'] += 1
                        else:
                            player_stats[profile_id]['factions'][faction_id]['losses'] += 1

                        # Takım arkadaşları ve rakipleri kaydet
                        # Takım arkadaşlarını bul
                        for teammate_id in team_data[team_id]['players']:
                            if teammate_id != profile_id:
                                if teammate_id not in player_stats[profile_id]['team_mates']:
                                    player_stats[profile_id]['team_mates'][teammate_id] = {'wins': 0, 'losses': 0}

                                if won:
                                    player_stats[profile_id]['team_mates'][teammate_id]['wins'] += 1
                                else:
                                    player_stats[profile_id]['team_mates'][teammate_id]['losses'] += 1

                        # Rakipleri bul
                        for enemy_team_id, enemy_team_info in team_data.items():
                            if enemy_team_id != team_id:
                                for opponent_id in enemy_team_info['players']:
                                    if opponent_id not in player_stats[profile_id]['opponents']:
                                        player_stats[profile_id]['opponents'][opponent_id] = {'wins': 0, 'losses': 0}

                                    if won:
                                        player_stats[profile_id]['opponents'][opponent_id]['wins'] += 1
                                    else:
                                        player_stats[profile_id]['opponents'][opponent_id]['losses'] += 1

                    total_matches += 1

                    # Her 1000 maçta bir durum raporu
                    if total_matches % 1000 == 0:
                        logger.info(f"İşlenen maç: {total_matches}, Oyuncu sayısı: {len(player_stats)}")

            except Exception as e:
                logger.error(f"Dosya işleme hatası ({file}): {e}")

        logger.info(f"Toplam {total_matches} maç işlendi, {len(player_stats)} oyuncu bulundu")

        # İstatistikleri kaydet
        self.save_player_stats(player_stats)

        return player_stats
    def _process_matches(self, matches, player_stats):
        """Maçları işleyerek oyuncu istatistiklerini günceller

        Args:
            matches: İşlenecek maç listesi
            player_stats: Güncellenecek oyuncu istatistikleri sözlüğü
        """
        for match in matches:
            # Maç detaylarını al
            match_id = match.get('id', 0)
            match_type = match.get('matchtype_id', 0)
            map_name = match.get('mapname', 'Unknown')

            # Oyuncu sonuçlarını işle
            if 'matchhistoryreportresults' not in match:
                continue

            for player in match['matchhistoryreportresults']:
                profile_id = player.get('profile_id', 0)
                team_id = player.get('teamid', 0)
                race_id = player.get('race_id', 0)
                result_type = player.get('resulttype', -1)  # 0: kayıp, 1: kazanç

                # Geçersiz veri kontrolü
                if profile_id == 0 or team_id == 0 or result_type not in [0, 1]:
                    continue

                # Oyuncu istatistiklerini oluştur veya güncelle
                if profile_id not in player_stats:
                    player_stats[profile_id] = {
                        'matches': 0,
                        'wins': 0,
                        'losses': 0,
                        'match_types': defaultdict(int),
                        'maps': defaultdict(int),
                        'races': defaultdict(int),
                        'race_wins': defaultdict(int),
                        'map_wins': defaultdict(int),
                        'match_type_wins': defaultdict(int),
                        'recent_matches': []
                    }

                # Temel istatistikleri güncelle
                stats = player_stats[profile_id]
                stats['matches'] += 1

                if result_type == 1:
                    stats['wins'] += 1
                else:
                    stats['losses'] += 1

                # Detaylı istatistikleri güncelle
                stats['match_types'][match_type] += 1
                stats['maps'][map_name] += 1
                stats['races'][race_id] += 1

                if result_type == 1:
                    stats['race_wins'][race_id] += 1
                    stats['map_wins'][map_name] += 1
                    stats['match_type_wins'][match_type] += 1

                # Son 10 maçı sakla
                match_info = {
                    'match_id': match_id,
                    'match_type': match_type,
                    'map': map_name,
                    'race': race_id,
                    'team': team_id,
                    'result': result_type,
                    'timestamp': datetime.now(timezone.utc).timestamp()
                }

                stats['recent_matches'].append(match_info)
                if len(stats['recent_matches']) > 10:
                    stats['recent_matches'] = stats['recent_matches'][-10:]

    def calculate_player_metrics(self, player_stats):
        """Oyuncu istatistiklerinden anlamlı metrikler hesaplar

        Args:
            player_stats: Oyuncu istatistikleri sözlüğü

        Returns:
            Metrikler eklenmiş oyuncu istatistikleri sözlüğü
        """
        logger.info("Oyuncu metrikleri hesaplanıyor...")

        # Tüm oyuncular için metrikler hesapla
        for player_id, stats in player_stats.items():
            # Temel metrikler
            total_matches = stats['wins'] + stats['losses']

            if total_matches > 0:
                # Kazanma oranı
                win_rate = stats['wins'] / total_matches

                # Deneyim (toplam maç sayısı, logaritmik ölçekte)
                experience = np.log1p(total_matches)  # np.log1p(x) = log(1+x)

                # Son form (son 10 maç, eğer varsa)
                recent_matches = stats.get('match_history', [])[-10:]
                recent_wins = sum(1 for m in recent_matches if m.get('won', False))

                if recent_matches:
                    recent_form = recent_wins / len(recent_matches)
                else:
                    recent_form = 0.5  # Varsayılan değer

                # Kazanma streaki (ardışık kazanılan maç sayısı)
                win_streak = 0
                for match in reversed(stats.get('match_history', [])):
                    if match.get('won', False):
                        win_streak += 1
                    else:
                        break

                # Harita bazlı kazanma oranları
                map_win_rates = {}
                for map_name, map_stats in stats.get('map_stats', {}).items():
                    map_total = map_stats['wins'] + map_stats['losses']
                    if map_total >= 3:  # En az 3 maç oynamış olmalı
                        map_win_rates[map_name] = map_stats['wins'] / map_total
                    else:
                        # Çok az veri varsa genel kazanma oranını kullan
                        map_win_rates[map_name] = win_rate

                # Maç tipi bazlı kazanma oranları
                match_type_win_rates = {}
                for match_type, type_stats in stats.get('match_type_stats', {}).items():
                    type_total = type_stats['wins'] + type_stats['losses']
                    if type_total >= 3:  # En az 3 maç oynamış olmalı
                        match_type_win_rates[match_type] = type_stats['wins'] / type_total
                    else:
                        # Çok az veri varsa genel kazanma oranını kullan
                        match_type_win_rates[match_type] = win_rate

                # Faction bazlı kazanma oranları
                faction_win_rates = {}
                for faction_id, faction_stats in stats.get('factions', {}).items():
                    faction_total = faction_stats['wins'] + faction_stats['losses']
                    if faction_total >= 3:  # En az 3 maç oynamış olmalı
                        faction_win_rates[faction_id] = faction_stats['wins'] / faction_total
                    else:
                        # Çok az veri varsa genel kazanma oranını kullan
                        faction_win_rates[faction_id] = win_rate

                # En iyi faction
                best_faction = None
                best_faction_win_rate = 0
                for faction_id, win_rate_value in faction_win_rates.items():
                    faction_matches = stats['factions'][faction_id]['wins'] + stats['factions'][faction_id]['losses']
                    if faction_matches >= 5 and win_rate_value > best_faction_win_rate:
                        best_faction = faction_id
                        best_faction_win_rate = win_rate_value

                # En iyi harita
                best_map = None
                best_map_win_rate = 0
                for map_name, win_rate_value in map_win_rates.items():
                    map_matches = stats['map_stats'][map_name]['wins'] + stats['map_stats'][map_name]['losses']
                    if map_matches >= 5 and win_rate_value > best_map_win_rate:
                        best_map = map_name
                        best_map_win_rate = win_rate_value

                # En iyi takım arkadaşları
                best_teammates = []
                for teammate_id, teammate_stats in stats.get('team_mates', {}).items():
                    teammate_total = teammate_stats['wins'] + teammate_stats['losses']
                    if teammate_total >= 3:
                        teammate_win_rate = teammate_stats['wins'] / teammate_total
                        best_teammates.append((teammate_id, teammate_win_rate, teammate_total))

                # En çok maç yapılan takım arkadaşları (en çok maç ve en yüksek kazanma oranı)
                best_teammates.sort(key=lambda x: (x[1], x[2]), reverse=True)
                best_teammates = best_teammates[:5]  # En iyi 5
            else:
                # Maç yoksa varsayılan değerler
                win_rate = 0.5
                experience = 0
                recent_form = 0.5
                win_streak = 0
                map_win_rates = {}
                match_type_win_rates = {}
                faction_win_rates = {}
                best_faction = None
                best_map = None
                best_teammates = []

            # Metrikleri oyuncu istatistiklerine ekle
            stats['win_rate'] = win_rate
            stats['experience'] = experience
            stats['recent_form'] = recent_form
            stats['win_streak'] = win_streak
            stats['map_win_rates'] = map_win_rates
            stats['match_type_win_rates'] = match_type_win_rates
            stats['faction_win_rates'] = faction_win_rates
            stats['best_faction'] = best_faction
            stats['best_map'] = best_map
            stats['best_teammates'] = best_teammates

        logger.info(f"{len(player_stats)} oyuncu için metrikler hesaplandı")

        return player_stats
    def save_player_stats(self, player_stats):
        """Oyuncu istatistiklerini kaydeder

        Args:
            player_stats: Kaydedilecek oyuncu istatistikleri

        Returns:
            Kayıt başarılı mı
        """
        # Tarih bilgisi ekle
        timestamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
        filename = f"player_stats_{timestamp}.json"
        filepath = os.path.join(self.stats_dir, filename)

        # En son istatistik dosyasının adını da kaydet
        latest_filepath = os.path.join(self.stats_dir, "latest_player_stats.json")

        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(player_stats, f, indent=2)

            # En son istatistik dosyasını da güncelle
            with open(latest_filepath, 'w', encoding='utf-8') as f:
                json.dump(player_stats, f, indent=2)

            logger.info(f"Oyuncu istatistikleri kaydedildi: {filepath}")
            return True
        except Exception as e:
            logger.error(f"İstatistik kaydetme hatası: {e}")
            return False

    def load_player_stats(self, latest=True, filepath=None):
        """Oyuncu istatistiklerini yükler

        Args:
            latest: En son istatistikleri yükle
            filepath: Belirli bir dosyadan yükle (latest=False ise)

        Returns:
            Yüklenen oyuncu istatistikleri
        """
        if latest:
            filepath = os.path.join(self.stats_dir, "latest_player_stats.json")

        if not os.path.exists(filepath):
            logger.warning(f"İstatistik dosyası bulunamadı: {filepath}")
            return None

        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                player_stats = json.load(f)

            logger.info(f"{len(player_stats)} oyuncu için istatistikler yüklendi")
            return player_stats
        except json.JSONDecodeError as e:
            logger.error(f"JSON çözümleme hatası: {e}")
            return None
        except Exception as e:
            logger.error(f"Dosya okuma hatası: {e}")
            return None

    def get_player_metrics(self, profile_id, player_stats=None):
        """Belirli bir oyuncunun metriklerini alır

        Args:
            profile_id: Oyuncu ID'si
            player_stats: Mevcut istatistikler veya None

        Returns:
            Oyuncu metrikleri sözlüğü
        """
        if player_stats is None:
            player_stats = self.load_player_stats()

            if not player_stats:
                logger.error("Oyuncu istatistikleri yüklenemedi")
                return None

        if profile_id not in player_stats:
            logger.warning(f"{profile_id} ID'li oyuncu için istatistik bulunamadı")
            return None

        metrics = {}
        stats = player_stats[profile_id]

        # Temel metrikler
        metrics['matches'] = stats['matches']
        metrics['win_rate'] = stats.get('win_rate', stats['wins'] / stats['matches'] if stats['matches'] > 0 else 0)
        metrics['experience'] = stats.get('experience', 0)
        metrics['recent_form'] = stats.get('recent_form', 0)

        # Irk bazlı metrikler
        metrics['race_win_rates'] = stats.get('race_win_rates', {})
        metrics['race_expertise'] = stats.get('race_expertise', {})

        # Harita bazlı metrikler
        metrics['map_win_rates'] = stats.get('map_win_rates', {})

        # Maç tipi bazlı metrikler
        metrics['match_type_win_rates'] = stats.get('match_type_win_rates', {})

        return metrics

    def export_to_csv(self, player_stats=None, min_matches=10):
        """Oyuncu istatistiklerini CSV dosyasına aktarır

        Args:
            player_stats: Aktarılacak istatistikler veya None
            min_matches: Minimum maç sayısı filtresi

        Returns:
            CSV dosya yolu
        """
        if player_stats is None:
            player_stats = self.load_player_stats()

            if not player_stats:
                logger.error("Oyuncu istatistikleri yüklenemedi")
                return None

        # Veriyi DataFrame'e dönüştür
        data = []

        for profile_id, stats in player_stats.items():
            if stats['matches'] < min_matches:
                continue

            row = {
                'profile_id': profile_id,
                'matches': stats['matches'],
                'wins': stats['wins'],
                'losses': stats['losses'],
                'win_rate': stats.get('win_rate', 0),
                'experience': stats.get('experience', 0),
                'recent_form': stats.get('recent_form', 0)
            }

            # En çok kullanılan ırk
            if stats['races']:
                most_used_race = max(stats['races'].items(), key=lambda x: x[1])[0]
                row['most_used_race'] = most_used_race
                row['most_used_race_win_rate'] = stats.get('race_win_rates', {}).get(most_used_race, 0)

            # En çok oynanan harita
            if stats['maps']:
                most_played_map = max(stats['maps'].items(), key=lambda x: x[1])[0]
                row['most_played_map'] = most_played_map
                row['most_played_map_win_rate'] = stats.get('map_win_rates', {}).get(most_played_map, 0)

            # En çok oynanan maç tipi
            if stats['match_types']:
                most_played_type = max(stats['match_types'].items(), key=lambda x: x[1])[0]
                row['most_played_type'] = most_played_type
                row['most_played_type_win_rate'] = stats.get('match_type_win_rates', {}).get(most_played_type, 0)

            data.append(row)

        if not data:
            logger.warning(f"Minimum {min_matches} maç şartını sağlayan oyuncu bulunamadı")
            return None

        df = pd.DataFrame(data)

        # CSV dosyasına kaydet
        timestamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
        filename = f"player_stats_{timestamp}.csv"
        filepath = os.path.join(self.stats_dir, filename)

        df.to_csv(filepath, index=False)
        logger.info(f"Oyuncu istatistikleri CSV'ye aktarıldı: {filepath}")

        return filepath


# Test işlevi
if __name__ == "__main__":
    builder = COH2StatsBuilder()

    # Oyuncu istatistiklerini oluştur
    player_stats = builder.build_player_stats(days_back=7)

    if player_stats:
        # Metrikleri hesapla
        player_stats = builder.calculate_player_metrics(player_stats)

        # İstatistikleri kaydet
        builder.save_player_stats(player_stats)

        # CSV'ye aktar
        builder.export_to_csv(player_stats)

        # Örnek bir oyuncunun metriklerini göster
        if player_stats:
            sample_player_id = next(iter(player_stats.keys()))
            metrics = builder.get_player_metrics(sample_player_id, player_stats)

            print(f"\nÖrnek Oyuncu ({sample_player_id}) Metrikleri:")
            print(f"Maç sayısı: {metrics['matches']}")
            print(f"Kazanma oranı: %{metrics['win_rate'] * 100:.1f}")
            print(f"Deneyim puanı: {metrics['experience']:.2f}")
            print(f"Son form: %{metrics['recent_form'] * 100:.1f}")

            print("\nIrk Bazlı Kazanma Oranları:")
            for race_id, rate in metrics['race_win_rates'].items():
                print(f"Irk {race_id}: %{rate * 100:.1f}")

            print("\nHarita Bazlı Kazanma Oranları:")
            for map_name, rate in list(metrics['map_win_rates'].items())[:5]:
                print(f"{map_name}: %{rate * 100:.1f}")