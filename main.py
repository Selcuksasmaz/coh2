#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import logging
import argparse
import time
import numpy as np
import pandas as pd
from datetime import datetime, timedelta, timezone

from coh2_data_fetcher import COH2DataFetcher
from coh2_stats_builder import COH2StatsBuilder
from coh2_predictor import COH2Predictor

# Klasör yapıları
DATA_DIR = "data"
STATS_DIR = "stats"
MODEL_DIR = "models"
RESULTS_DIR = "results"

# Logging yapılandırması
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("coh2_main.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("COH2Main")


def setup_directories():
    """Gerekli klasörleri oluşturur"""
    for directory in [DATA_DIR, STATS_DIR, MODEL_DIR, RESULTS_DIR]:
        if not os.path.exists(directory):
            os.makedirs(directory)
            logger.info(f"'{directory}' klasörü oluşturuldu")


def fetch_data(days_back):
    """Belirtilen gün sayısı kadar geriye giderek maç verilerini indirir

    Args:
        days_back: Kaç gün geriye gidileceği
    """
    fetcher = COH2DataFetcher(DATA_DIR)

    logger.info(f"Son {days_back} gün için veri indiriliyor...")

    total_matches = 0
    for day in range(1, days_back + 1):
        date = datetime.now(timezone.utc) - timedelta(days=day)
        date_str = date.strftime('%Y-%m-%d')

        logger.info(f"{date_str} tarihi için veri indiriliyor...")
        matches = fetcher.fetch_matches(date)

        if matches:
            total_matches += len(matches)
            logger.info(f"{date_str}: {len(matches)} maç indirildi")
        else:
            logger.warning(f"{date_str}: Veri bulunamadı veya indirilemedi")

    logger.info(f"Toplam {total_matches} maç indirildi")
    return total_matches


def build_stats():
    """Oyuncu istatistiklerini oluşturur"""
    stats_builder = COH2StatsBuilder(DATA_DIR, STATS_DIR)

    logger.info("Oyuncu istatistikleri oluşturuluyor...")
    player_stats = stats_builder.build_player_stats()

    if player_stats:
        logger.info("Oyuncu metrikleri hesaplanıyor...")
        player_stats = stats_builder.calculate_player_metrics(player_stats)

        logger.info("Oyuncu istatistikleri kaydediliyor...")
        stats_builder.save_player_stats(player_stats)

        logger.info(f"{len(player_stats)} oyuncu için istatistikler oluşturuldu")
        return len(player_stats)
    else:
        logger.warning("İstatistik oluşturulamadı, veri bulunamadı")
        return 0


def inspect_data():
    """Veri yapısını inceler ve anlamak için örnek veriyi dosyaya kaydeder"""
    fetcher = COH2DataFetcher(DATA_DIR)

    print("\n===== Veri Yapısı İncelemesi =====")

    # Son 3 günü incele
    for day in range(1, 4):
        date = datetime.now(timezone.utc) - timedelta(days=day)
        date_str = date.strftime('%Y-%m-%d')
        print(f"\n{date_str} Tarihli Veri İncelemesi:")

        # Maçları yükle
        matches = fetcher.load_matches(date)

        if not matches or len(matches) == 0:
            print(f"{date_str}: İncelenecek maç bulunamadı")
            continue

        # Örnek bir maç al
        sample_match = matches[0]

        # Dosyaya kaydet
        with open(f'sample_match_{date_str}.json', 'w', encoding='utf-8') as f:
            import json
            json.dump(sample_match, f, indent=2)

        print(f"Örnek maç yapısı 'sample_match_{date_str}.json' dosyasına kaydedildi")
        print(f"Maç ID: {sample_match.get('id')}")
        print(f"Maç tipi: {sample_match.get('matchtype_id')}")
        print(f"Harita: {sample_match.get('mapname')}")

        # Oyuncu verilerini incele
        if 'matchhistoryreportresults' in sample_match:
            players = sample_match['matchhistoryreportresults']
            print(f"Oyuncu sayısı: {len(players)}")

            # Takım bilgilerini topla
            team_ids = set()
            for player in players:
                team_id = player.get('teamid')
                if team_id is not None:
                    team_ids.add(team_id)

            print(f"Takım ID'leri: {sorted(list(team_ids))}")

            # İlk iki oyuncuyu göster
            if len(players) >= 2:
                print("\nİlk iki oyuncu:")
                for i, player in enumerate(players[:2]):
                    print(f"Oyuncu {i + 1}:")
                    print(f"  profile_id: {player.get('profile_id')}")
                    print(f"  team_id: {player.get('teamid')}")
                    print(f"  result_type: {player.get('resulttype')}")
                    print(f"  diğer alanlar: {sorted(player.keys())}")

        # Filtered matches de incele
        filtered = fetcher.filter_matches(matches, matchtype_ids=[1, 2])
        print(f"\nFiltrelenmiş maç sayısı (1v1 ve 2v2): {len(filtered)}")

        # İstatistiksel analiz
        if filtered:
            # Maç tiplerini analiz et
            match_types = {}
            for match in filtered:
                match_type = match.get('matchtype_id', 'Bilinmiyor')
                match_types[match_type] = match_types.get(match_type, 0) + 1

            print("Maç tipleri dağılımı:")
            for match_type, count in match_types.items():
                print(f"  Tip {match_type}: {count} maç")

            # Takım sayılarını analiz et
            team_counts = {}
            for match in filtered[:100]:  # İlk 100 maçı incele
                if 'matchhistoryreportresults' in match:
                    team_ids = set()
                    for player in match['matchhistoryreportresults']:
                        team_id = player.get('teamid')
                        if team_id is not None:
                            team_ids.add(team_id)

                    team_count = len(team_ids)
                    team_counts[team_count] = team_counts.get(team_count, 0) + 1

            print("Takım sayıları dağılımı (ilk 100 maç):")
            for count, frequency in team_counts.items():
                print(f"  {count} takım: {frequency} maç")


def train_model(model_type='ensemble', days_back=30, tune_hyperparams=True, real_data_only=False):
    """Tahmin modeli eğitir ve kaydeder

    Args:
        model_type: Kullanılacak model tipi ('rf', 'gb', 'xgb', 'auto', 'ensemble')
        days_back: Kaç gün geriye gidilerek veri kullanılacağı
        tune_hyperparams: Hiperparametre optimizasyonu yapılsın mı
        real_data_only: Sadece gerçek veri kullanılsın mı (örnek veri olmasın)
    """
    predictor = COH2Predictor(DATA_DIR, STATS_DIR, MODEL_DIR)

    # Oyuncu istatistiklerini yükle
    stats_builder = COH2StatsBuilder(DATA_DIR, STATS_DIR)
    player_stats = stats_builder.load_player_stats()

    if not player_stats:
        logger.warning("Oyuncu istatistikleri bulunamadı, oluşturuluyor...")
        player_stats = stats_builder.build_player_stats()

        if player_stats:
            player_stats = stats_builder.calculate_player_metrics(player_stats)
            stats_builder.save_player_stats(player_stats)
        else:
            logger.error("İstatistikler oluşturulamadı, model eğitilemez")
            return False

    # Metriklerin hesaplanmış olduğunu kontrol et
    if player_stats and 'win_rate' not in next(iter(player_stats.values()), {}):
        logger.info("Oyuncu metrikleri hesaplanıyor...")
        player_stats = stats_builder.calculate_player_metrics(player_stats)
        stats_builder.save_player_stats(player_stats)

    # Eğitim verisi hazırla - daha fazla gün verisini kullan
    logger.info(f"Eğitim verisi hazırlanıyor (son {days_back} gün)...")
    df = predictor.prepare_training_data(player_stats, days_back=days_back)

    # Eğer sadece gerçek veri isteniyorsa ve veri oluşturulmadıysa çık
    if real_data_only and (df is None or len(df) < 100):
        logger.error("Yeterli gerçek veri bulunamadı ve örnek veri kullanımı devre dışı bırakıldı")
        return False

    # Model eğitimi - ensemble ve hiperparametre optimizasyonu varsayılan olarak aktif
    logger.info(
        f"Model eğitimi başlıyor (model tipi: {model_type}, hiperparametre optimizasyonu: {tune_hyperparams})...")
    model = predictor.train_model(df, model_type=model_type, tune_hyperparams=tune_hyperparams)

    if model is None:
        logger.error("Model eğitilemedi")
        return False

    # Modeli kaydet
    logger.info("Model kaydediliyor...")
    filepath = predictor.save_model()

    if filepath:
        logger.info(f"Model başarıyla eğitildi ve kaydedildi: {filepath}")
        # Özellik önemlerini göster
        try:
            # İlk önce metot olarak dene
            feature_importance = predictor.get_feature_importance()
        except AttributeError:
            # Metot yoksa doğrudan özelliğe eriş
            feature_importance = predictor.feature_importance

        if feature_importance and isinstance(feature_importance, dict):
            top_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)[:10]
            logger.info("En önemli 10 özellik:")
            for feature, importance in top_features:
                logger.info(f"  {feature}: {importance:.4f}")
        return True
    else:
        logger.error("Model kaydedilemedi")
        return False


def test_predictions(num_matches=100, use_oldest_data=False):
    """Test için tahminler yapar ve sonuçları kaydeder

    Args:
        num_matches: Test edilecek maç sayısı
        use_oldest_data: En eski verilerle test edilsin mi (False ise en yeni veriler)
    """
    predictor = COH2Predictor(DATA_DIR, STATS_DIR, MODEL_DIR)

    # Model yükle
    if not predictor.load_model():
        logger.error("Model yüklenemedi, önce model eğitmeniz gerekiyor")
        return False

    # Oyuncu istatistiklerini yükle
    stats_builder = COH2StatsBuilder(DATA_DIR, STATS_DIR)
    player_stats = stats_builder.load_player_stats()

    if not player_stats:
        logger.error("Oyuncu istatistikleri bulunamadı")
        return False

    # Metriklerin hesaplanmış olduğunu kontrol et
    if 'win_rate' not in next(iter(player_stats.values()), {}):
        logger.info("Oyuncu metrikleri hesaplanıyor...")
        player_stats = stats_builder.calculate_player_metrics(player_stats)

    # Test için veri yükle
    logger.info("Test için maç verileri yükleniyor...")

    # Kullanılacak tarihi belirle
    fetcher = predictor.stats_builder.fetcher

    if use_oldest_data:
        # En eski veriyi bul
        oldest_date = None
        for day in range(365, 0, -1):  # En fazla 1 yıl geriye git
            date = datetime.now(timezone.utc) - timedelta(days=day)
            file_path = fetcher._get_data_file_path(date)
            if os.path.exists(file_path):
                oldest_date = date
                break

        if oldest_date:
            logger.info(f"En eski tarih için test yapılıyor: {oldest_date.strftime('%Y-%m-%d')}")
            matches = fetcher.load_matches(oldest_date)
        else:
            logger.warning("En eski tarih bulunamadı, dünün verisi kullanılacak")
            matches = fetcher.load_matches(datetime.now(timezone.utc) - timedelta(days=1))
    else:
        # En yeni veriyi kullan
        yesterday = datetime.now(timezone.utc) - timedelta(days=1)
        matches = fetcher.load_matches(yesterday)

        if not matches:
            logger.warning("Test için veri bulunamadı, 2 gün öncesine bakılıyor...")
            matches = fetcher.load_matches(datetime.now(timezone.utc) - timedelta(days=2))

    if not matches:
        logger.error("Test için maç verisi bulunamadı")
        return False

    # Sadece 1v1 ve 2v2 maçlarını al
    filtered_matches = fetcher.filter_matches(matches, matchtype_ids=[1, 2])

    if not filtered_matches:
        logger.error("Test için uygun maç bulunamadı")
        return False

    # İstenilen sayıda maç al
    test_matches = filtered_matches[:num_matches]

    # Tahmin yap
    logger.info(f"{len(test_matches)} maç için tahmin yapılıyor...")
    start_time = time.time()
    results = predictor.batch_predict(test_matches, player_stats)
    elapsed_time = time.time() - start_time

    if not results:
        logger.error("Tahmin yapılamadı")
        return False

    # Sonuçları kaydet
    now = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
    result_file = os.path.join(RESULTS_DIR, f"test_predictions_{now}.txt")

    with open(result_file, 'w', encoding='utf-8') as f:
        # Başlık satırı
        f.write("Maç ID\tTahmin Edilen Kazanan\tTakım 1 Olasılığı\tTakım 2 Olasılığı\tGüven\tHarita\tDoğru Mu?\n")

        # Her bir tahmin için
        for result in results:
            correct = "Evet" if result.get('correct_prediction',
                                           False) else "Hayır" if 'actual_winner' in result else "Bilinmiyor"

            line = f"{result['match_id']}\t"
            line += f"Takım {result['predicted_winner']}\t"
            line += f"{result['team1_win_probability']:.4f}\t"
            line += f"{result['team2_win_probability']:.4f}\t"
            line += f"{result['confidence']:.4f}\t"
            line += f"{result['map']}\t"
            line += f"{correct}\n"

            f.write(line)

    # Başarı oranını hesapla
    if 'correct_prediction' in results[0]:
        correct = sum(1 for r in results if r['correct_prediction'])
        accuracy = correct / len(results)
        logger.info(f"Tahmin doğruluğu: {accuracy:.4f} ({correct}/{len(results)})")
        logger.info(f"Tahmin süresi: {elapsed_time:.2f} saniye, {len(results) / elapsed_time:.1f} maç/saniye")

    logger.info(f"Test tahminleri kaydedildi: {result_file}")
    return True


def predict_custom_match():
    """Özel bir maç için tahmin yapar"""
    predictor = COH2Predictor(DATA_DIR, STATS_DIR, MODEL_DIR)

    # Model yükle
    if not predictor.load_model():
        print("Model yüklenemedi, önce model eğitmeniz gerekiyor")
        return False

    print("\n===== Özel Maç Tahmini =====")
    print("\nHarita adı giriniz (örn. Kholodny Ferma):")
    map_name = input("> ")

    print("\nMaç tipi seçin:")
    print("1) 1v1")
    print("2) 2v2")
    print("3) 3v3")
    print("4) 4v4")

    try:
        match_type = int(input("> "))
        if match_type not in [1, 2, 3, 4]:
            print("Geçersiz maç tipi. Varsayılan olarak 1v1 seçildi.")
            match_type = 1
    except ValueError:
        print("Geçersiz giriş. Varsayılan olarak 1v1 seçildi.")
        match_type = 1

    # Takım 1 oyuncuları
    team1_players = []
    team1_size = match_type

    print(f"\nTakım 1 Oyuncularını Girin ({team1_size} oyuncu):")
    for i in range(team1_size):
        print(f"{i + 1}. oyuncu profile_id:")
        try:
            player_id = int(input("> "))
            team1_players.append(player_id)
        except ValueError:
            print("Geçersiz giriş, rastgele bir ID kullanılacak")
            team1_players.append(123456)

    # Takım 2 oyuncuları
    team2_players = []
    team2_size = match_type

    print(f"\nTakım 2 Oyuncularını Girin ({team2_size} oyuncu):")
    for i in range(team2_size):
        print(f"{i + 1}. oyuncu profile_id:")
        try:
            player_id = int(input("> "))
            team2_players.append(player_id)
        except ValueError:
            print("Geçersiz giriş, rastgele bir ID kullanılacak")
            team2_players.append(987654)

    # Tahmin yap
    result = predictor.predict_from_player_ids(team1_players, team2_players, map_name, match_type)

    if not result:
        print("Tahmin yapılamadı, oyuncu verileri yetersiz olabilir")
        return False

    # Sonuçları göster
    print("\n===== Tahmin Sonucu =====")
    print(f"Tahmin: Takım {result['predicted_winner']} kazanacak")
    print(f"Takım 1 kazanma olasılığı: %{result['team1_win_probability'] * 100:.1f}")
    print(f"Takım 2 kazanma olasılığı: %{result['team2_win_probability'] * 100:.1f}")
    print(f"Güven: %{result['confidence'] * 100:.1f}")
    print(f"Harita: {result['map']}")
    print(f"Maç tipi: {result['match_type']}v{result['match_type']}")

    # Sonuçları dosyaya kaydet
    now = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
    result_file = os.path.join(RESULTS_DIR, f"custom_prediction_{now}.txt")

    with open(result_file, 'w', encoding='utf-8') as f:
        f.write("===== Özel Maç Tahmini =====\n\n")
        f.write(f"Tahmin: Takım {result['predicted_winner']} kazanacak\n")
        f.write(f"Takım 1 kazanma olasılığı: %{result['team1_win_probability'] * 100:.1f}\n")
        f.write(f"Takım 2 kazanma olasılığı: %{result['team2_win_probability'] * 100:.1f}\n")
        f.write(f"Güven: %{result['confidence'] * 100:.1f}\n")
        f.write(f"Harita: {result['map']}\n")
        f.write(f"Maç tipi: {result['match_type']}v{result['match_type']}\n\n")

        f.write("Takım 1 oyuncuları:\n")
        for player_id in team1_players:
            f.write(f"- {player_id}\n")

        f.write("\nTakım 2 oyuncuları:\n")
        for player_id in team2_players:
            f.write(f"- {player_id}\n")

        # Veri kaynağını belirt
        f.write("\n\nVeri kaynağı: coh2stats.com")

    print(f"\nSonuç kaydedildi: {result_file}")
    return True


def update_player_stats():
    """Oyuncu istatistiklerini günceller ve genişletir"""
    stats_builder = COH2StatsBuilder(DATA_DIR, STATS_DIR)

    # Mevcut istatistikleri yükle
    existing_stats = stats_builder.load_player_stats()
    num_existing = len(existing_stats) if existing_stats else 0
    print(f"Mevcut oyuncu sayısı: {num_existing}")

    # Son 60 günden tüm oyuncuları tara
    all_players = set()
    fetcher = COH2DataFetcher(DATA_DIR)

    print("Tüm oyuncuları tarama...")
    for day in range(1, 61):
        date = datetime.now(timezone.utc) - timedelta(days=day)
        matches = fetcher.load_matches(date)

        if not matches:
            continue

        for match in matches:
            if 'matchhistoryreportresults' in match:
                for player in match['matchhistoryreportresults']:
                    player_id = player.get('profile_id')
                    if player_id:
                        all_players.add(int(player_id))

    print(f"Toplam benzersiz oyuncu sayısı: {len(all_players)}")

    # Mevcut olmayan oyuncuları ekle
    if existing_stats:
        new_players = all_players - set(existing_stats.keys())
        print(f"Eklenecek yeni oyuncu sayısı: {len(new_players)}")

        # Yeni oyuncular için varsayılan istatistikler oluştur
        for player_id in new_players:
            existing_stats[player_id] = {
                'wins': 0,
                'losses': 0,
                'matches': 0,
                'win_rate': 0.5,
                'experience': 1,
                'recent_form': 0.5,
                'last_match_date': None,
                'map_stats': {},
                'match_type_stats': {},
                'factions': {},
                'map_win_rates': {},
                'match_type_win_rates': {}
            }

        # Güncellenmiş istatistikleri kaydet
        stats_builder.save_player_stats(existing_stats)
        print(f"Oyuncu istatistikleri güncellendi. Yeni toplam: {len(existing_stats)}")
    else:
        print("Mevcut istatistik bulunamadı, önce stats_builder.build_player_stats() çalıştırın")
def show_model_info():
    """Model bilgilerini gösterir"""
    predictor = COH2Predictor(DATA_DIR, STATS_DIR, MODEL_DIR)
    if predictor.load_model():
        # Model bilgilerini doğrudan al
        model_info = predictor.model_info

        print("\n===== Model Bilgileri =====")
        print(f"Model tipi: {model_info.get('type', 'Bilinmiyor')}")
        print(f"Doğruluk oranı: %{model_info.get('accuracy', 0) * 100:.2f}")
        print(f"F1 skoru: {model_info.get('f1_score', 0):.4f}")
        print(f"ROC AUC: {model_info.get('roc_auc', 0):.4f}")
        print(f"Örnek sayısı: {model_info.get('n_samples', 0)}")
        print(f"Oluşturulma tarihi: {model_info.get('created_at', 'Bilinmiyor')}")

        # Özellik önemleri
        try:
            # İlk önce metot olarak dene
            feature_importance = predictor.get_feature_importance()
        except AttributeError:
            # Metot yoksa doğrudan özelliğe eriş
            feature_importance = predictor.feature_importance

        if feature_importance and isinstance(feature_importance, dict):
            top_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)[:10]
            print("\nEn önemli 10 özellik:")
            for feature, importance in top_features:
                print(f"  {feature}: {importance:.4f}")
        return True
    else:
        print("Model yüklenemedi, önce model eğitmeniz gerekiyor")
        return False


def debug_maç_işleme():
    """Maç işleme sürecini ayrıntılı debug eder"""
    print("\n===== Maç İşleme Debug =====")

    # Örnek bir maç seç
    fetcher = COH2DataFetcher(DATA_DIR)
    yesterday = datetime.now(timezone.utc) - timedelta(days=1)
    matches = fetcher.load_matches(yesterday)

    if not matches:
        print("Debug için maç bulunamadı, 2 gün öncesine bakılıyor...")
        matches = fetcher.load_matches(datetime.now(timezone.utc) - timedelta(days=2))

    if not matches:
        print("Debug için maç verisi bulunamadı")
        return False

    # Sadece 1v1 ve 2v2 maçlarını al
    filtered_matches = fetcher.filter_matches(matches, matchtype_ids=[1, 2])

    if not filtered_matches:
        print("Debug için uygun maç bulunamadı")
        return False

    # İlk maçı incele
    sample_match = filtered_matches[0]
    match_id = sample_match.get('id', 'Bilinmiyor')
    print(f"Debug için seçilen maç: ID={match_id}")

    # Oyuncu verilerini incele
    if 'matchhistoryreportresults' in sample_match:
        players = sample_match['matchhistoryreportresults']
        print(f"Oyuncu sayısı: {len(players)}")

        # Takım bilgilerini topla
        team_data = {}
        for player in players:
            profile_id = player.get('profile_id')
            team_id = player.get('teamid')
            result_type = player.get('resulttype')

            if team_id is not None:
                if team_id not in team_data:
                    team_data[team_id] = {'players': [], 'winner': False}

                team_data[team_id]['players'].append(profile_id)

                # Kazanan takımı belirle
                if result_type == 1:
                    team_data[team_id]['winner'] = True

        print(f"Takım sayısı: {len(team_data)}")

        # Takımları göster
        for team_id, info in team_data.items():
            winner_str = "Kazanan" if info['winner'] else "Kaybeden"
            print(f"Takım {team_id} ({winner_str}):")
            for player_id in info['players']:
                print(f"  Oyuncu: {player_id}")

    # Maç özelliklerini çıkarmayı dene
    print("\nMaç özelliklerini çıkarma deneniyor...")

    stats_builder = COH2StatsBuilder(DATA_DIR, STATS_DIR)
    player_stats = stats_builder.load_player_stats()

    if not player_stats:
        print("Oyuncu istatistikleri bulunamadı")
        return False

    predictor = COH2Predictor(DATA_DIR, STATS_DIR, MODEL_DIR)
    try:
        features = predictor._extract_match_features(sample_match, player_stats)

        if features:
            print("Maç özellikleri başarıyla çıkarıldı:")
            for key, value in features.items():
                print(f"  {key}: {value}")
        else:
            print("Maç özellikleri çıkarılamadı (None döndü)")
    except Exception as e:
        print(f"Maç özellikleri çıkarma hatası: {e}")

    return True


def interactive_menu():
    """Kullanıcıya interaktif menü sunar"""
    setup_directories()

    while True:
        print("\n===== COH2 Maç Tahmin Sistemi =====")
        print("1. Veri İndir")
        print("2. Oyuncu İstatistiklerini Oluştur")
        print("3. Tahmin Modelini Eğit")
        print("4. Test Tahminleri Yap")
        print("5. Özel Maç Tahmini Yap")
        print("6. Model Bilgilerini Göster")
        print("7. Daha Fazla Veri İndir (30 gün)")
        print("8. Veri Yapısını İncele")
        print("9. Maç İşleme Debug")
        print("10. Oyuncu İstatistiklerini Genişlet")
        print("0. Çıkış")
        print("\nVeri kaynağı: coh2stats.com")

        choice = input("\nSeçiminiz: ")

        if choice == "1":
            days = input("Kaç gün geriye gidilsin: ")
            try:
                days = int(days)
                fetch_data(days)
            except ValueError:
                print("Geçersiz giriş. Lütfen bir sayı girin.")

        elif choice == "2":
            build_stats()

        elif choice == "3":
            print("\nModel tipi seçin:")
            print("1) Otomatik (en iyisini seç)")
            print("2) Random Forest")
            print("3) Gradient Boosting")
            print("4) XGBoost")
            print("5) Ensemble (hepsini birleştir)")

            model_choice = input("\nSeçiminiz: ")

            if model_choice == "1":
                model_type = "auto"
            elif model_choice == "2":
                model_type = "rf"
            elif model_choice == "3":
                model_type = "gb"
            elif model_choice == "4":
                model_type = "xgb"
            elif model_choice == "5":
                model_type = "ensemble"
            else:
                print("Geçersiz seçim. Ensemble mod kullanılacak.")
                model_type = "ensemble"

            tune = input("\nHiperparametre optimizasyonu yapılsın mı? (e/h): ")
            tune_hyperparams = tune.lower() in ["e", "evet", "y", "yes"]

            days = input("\nKaç günlük veri kullanılsın? (önerilen: 30): ")
            try:
                days_back = int(days)
            except ValueError:
                days_back = 30
                print("Geçersiz giriş. 30 gün kullanılacak.")

            real_only = input("\nSadece gerçek veriler kullanılsın mı? (e/h): ")
            real_data_only = real_only.lower() in ["e", "evet", "y", "yes"]

            train_model(model_type=model_type, days_back=days_back,
                        tune_hyperparams=tune_hyperparams, real_data_only=real_data_only)

        elif choice == "4":
            num = input("Kaç maç test edilsin: ")
            try:
                num = int(num)
                use_oldest = input("Test için en eski verileri kullanmak ister misiniz? (e/h): ")
                use_oldest_data = use_oldest.lower() in ["e", "evet", "y", "yes"]
                test_predictions(num, use_oldest_data)
            except ValueError:
                print("Geçersiz giriş. Lütfen bir sayı girin.")

        elif choice == "5":
            predict_custom_match()

        elif choice == "6":
            show_model_info()

        elif choice == "7":
            print("30 günlük veri indiriliyor...")
            fetch_data(30)

        elif choice == "8":
            inspect_data()

        elif choice == "9":
            debug_maç_işleme()
        elif choice == "10":
            update_player_stats()
        elif choice == "0":
            print("Program sonlandırılıyor...")
            break

        else:
            print("Geçersiz seçim. Lütfen tekrar deneyin.")


def main():
    """Ana program fonksiyonu"""
    parser = argparse.ArgumentParser(description='COH2 Maç Tahmin Sistemi')

    parser.add_argument('--fetch', type=int, help='Belirtilen gün sayısı kadar geriye giderek veri indir')
    parser.add_argument('--build-stats', action='store_true', help='Oyuncu istatistiklerini oluştur')
    parser.add_argument('--train', action='store_true', help='Tahmin modelini eğit')
    parser.add_argument('--test', type=int, help='Belirtilen sayıda maç için test tahminleri yap')
    parser.add_argument('--predict', action='store_true', help='Özel maç tahmini yap')
    parser.add_argument('--model-info', action='store_true', help='Model bilgilerini göster')
    parser.add_argument('--model-type', choices=['auto', 'rf', 'gb', 'xgb', 'ensemble'], default='ensemble',
                        help='Model tipi')
    parser.add_argument('--tune', action='store_true', help='Hiperparametre optimizasyonu yap')
    parser.add_argument('--days', type=int, default=30, help='Eğitim için kullanılacak gün sayısı')
    parser.add_argument('--inspect-data', action='store_true', help='Veri yapısını incele')
    parser.add_argument('--debug-match', action='store_true', help='Maç işleme sürecini debug et')
    parser.add_argument('--real-data-only', action='store_true', help='Sadece gerçek veri kullan, örnek veri kullanma')

    args = parser.parse_args()

    # Klasörleri oluştur
    setup_directories()

    # Komut satırı parametrelerine göre işlem yap
    if args.fetch:
        fetch_data(args.fetch)

    if args.build_stats:
        build_stats()

    if args.train:
        train_model(model_type=args.model_type, days_back=args.days,
                    tune_hyperparams=args.tune, real_data_only=args.real_data_only)

    if args.test:
        test_predictions(args.test)

    if args.predict:
        predict_custom_match()

    if args.model_info:
        show_model_info()

    if args.inspect_data:
        inspect_data()

    if args.debug_match:
        debug_maç_işleme()

    # Eğer hiçbir parametre verilmediyse interaktif menüyü göster
    if not (args.fetch or args.build_stats or args.train or args.test or
            args.predict or args.model_info or args.inspect_data or args.debug_match):
        interactive_menu()


if __name__ == "__main__":
    main()