#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import json
import logging
import requests
from datetime import datetime, timedelta, timezone

# Logging yapılandırması
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("coh2_data_fetcher.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("COH2DataFetcher")


class COH2DataFetcher:
    def __init__(self, data_dir="data"):
        """Company of Heroes 2 maç verilerini indiren ve işleyen sınıf

        Args:
            data_dir: Verilerin saklanacağı klasör
        """
        self.data_dir = data_dir

        # Veri klasörünü oluştur
        if not os.path.exists(data_dir):
            os.makedirs(data_dir)
            logger.info(f"'{data_dir}' klasörü oluşturuldu")

    def fetch_matches(self, date):
        """Belirli bir tarih için maç verilerini indirir

        Args:
            date: Veri indirilecek tarih (datetime nesnesi)

        Returns:
            İndirilen maç listesi veya None
        """
        date_str = date.strftime('%Y-%m-%d')
        filename = f"matches_{date_str}.json"
        filepath = os.path.join(self.data_dir, filename)

        # Dosya zaten varsa, doğrudan yükle
        if os.path.exists(filepath):
            logger.info(f"{date_str} tarihi için veriler zaten indirilmiş, dosyadan yükleniyor...")
            return self.load_matches(date)

        # COH2Stats.com'dan veri indirme
        logger.info(f"{date_str} tarihi için COH2Stats.com'dan veriler indiriliyor...")

        # Unix timestamp hesaplama (gün başlangıcı UTC 00:00:00)
        timestamp = int(datetime(date.year, date.month, date.day, 0, 0, 0, tzinfo=timezone.utc).timestamp())

        # Doğru API URL'sini oluştur
        api_url = f"https://storage.coh2stats.com/matches/matches-{timestamp}.json"

        logger.info(f"API URL: {api_url}")

        try:
            response = requests.get(api_url, timeout=30)

            # Yanıt durumunu logla
            logger.info(f"API yanıt kodu: {response.status_code}")

            response.raise_for_status()  # HTTP hataları için

            data = response.json()

            if not data or 'matches' not in data:
                logger.warning(f"{date_str} tarihi için veri bulunamadı")
                return None

            matches = data['matches']

            if not matches:
                logger.warning(f"{date_str} tarihi için maç bulunamadı")
                return None

            # Verileri dosyaya kaydet
            os.makedirs(os.path.dirname(filepath), exist_ok=True)
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(matches, f, indent=2)

            logger.info(f"{date_str} tarihi için {len(matches)} maç indirildi ve kaydedildi")
            return matches

        except requests.exceptions.RequestException as e:
            logger.error(f"API isteği hatası: {e}")
            return None
        except json.JSONDecodeError as e:
            logger.error(f"JSON çözümleme hatası: {e}")
            return None
        except Exception as e:
            logger.error(f"Beklenmeyen hata: {e}")
            return None

    def fetch_matches_for_date(self, date):
        """Geriye dönük uyumluluk için eski metodun yeni metoda yönlendirilmesi

        Args:
            date: Veri indirilecek tarih

        Returns:
            İndirilen maç listesi veya None
        """
        return self.fetch_matches(date)

    def load_matches(self, date):
        """Belirli bir tarih için kaydedilmiş maç verilerini yükler

        Args:
            date: Yüklenecek veri tarihi

        Returns:
            Yüklenen maç listesi veya None
        """
        date_str = date.strftime('%Y-%m-%d')
        filename = f"matches_{date_str}.json"
        filepath = os.path.join(self.data_dir, filename)

        if not os.path.exists(filepath):
            logger.warning(f"{date_str} tarihi için veri dosyası bulunamadı: {filepath}")
            return None

        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                matches = json.load(f)

            logger.info(f"{date_str} tarihi için {len(matches)} maç yüklendi")
            return matches
        except json.JSONDecodeError as e:
            logger.error(f"JSON çözümleme hatası: {e}")
            return None
        except Exception as e:
            logger.error(f"Dosya okuma hatası: {e}")
            return None

    def filter_matches(self, matches, matchtype_ids=None, min_players=2):
        """Maçları filtreler

        Args:
            matches: Filtrelenecek maç listesi
            matchtype_ids: Dahil edilecek maç tipi ID'leri (None ise tüm tipler)
            min_players: Minimum oyuncu sayısı

        Returns:
            Filtrelenmiş maç listesi
        """
        if matches is None:
            return []

        if matchtype_ids is None:
            matchtype_ids = [1, 2, 3, 4]  # Varsayılan olarak 1v1, 2v2, 3v3, 4v4

        filtered = []

        for match in matches:
            # Maç tipi kontrolü
            if match.get('matchtype_id') not in matchtype_ids:
                continue

            # Oyuncu sayısı kontrolü
            if 'matchhistoryreportresults' not in match or len(match['matchhistoryreportresults']) < min_players:
                continue

            # Geçerli sonuç kontrolü
            has_valid_result = False
            for player in match['matchhistoryreportresults']:
                if 'resulttype' in player and player['resulttype'] in [0, 1]:  # 0: kayıp, 1: kazanç
                    has_valid_result = True
                    break

            if not has_valid_result:
                continue

            filtered.append(match)

        logger.info(f"{len(filtered)} maç filtrelendi (toplam {len(matches)} maçtan)")
        return filtered

    def get_player_matches(self, player_id, days_back=30, matchtype_ids=None):
        """Belirli bir oyuncunun maçlarını bulur

        Args:
            player_id: Oyuncu ID'si
            days_back: Kaç gün geriye gidileceği
            matchtype_ids: Dahil edilecek maç tipi ID'leri

        Returns:
            Oyuncunun maçları listesi
        """
        player_matches = []

        for day in range(1, days_back + 1):
            date = datetime.now(timezone.utc) - timedelta(days=day)
            matches = self.load_matches(date)

            if not matches:
                continue

            # Maçları filtrele
            filtered_matches = self.filter_matches(matches, matchtype_ids)

            # Oyuncunun maçlarını bul
            for match in filtered_matches:
                for player in match['matchhistoryreportresults']:
                    if player.get('profile_id') == player_id:
                        player_matches.append(match)
                        break

        logger.info(f"{player_id} ID'li oyuncu için {len(player_matches)} maç bulundu")
        return player_matches

    def get_match_details(self, match_id):
        """Belirli bir maçın detaylarını alır

        Args:
            match_id: Maç ID'si

        Returns:
            Maç detayları sözlüğü veya None
        """
        # Son 30 günün verilerini tara
        for day in range(1, 30 + 1):
            date = datetime.now(timezone.utc) - timedelta(days=day)
            matches = self.load_matches(date)

            if not matches:
                continue

            # Maç ID'yi bul
            for match in matches:
                if match.get('id') == match_id:
                    logger.info(f"{match_id} ID'li maç bulundu")
                    return match

        logger.warning(f"{match_id} ID'li maç bulunamadı")
        return None


def inspect_data_structure(self, date=None):
    """API'den gelen veri yapısını inceleyip yazdırır

    Args:
        date: İncelenecek tarih (None ise bugün)
    """
    if date is None:
        date = datetime.now(timezone.utc) - timedelta(days=1)

    matches = self.load_matches(date)

    if not matches or len(matches) == 0:
        print("İncelenecek maç bulunamadı")
        return

    # Örnek bir maç al
    sample_match = matches[0]

    # Dosyaya kaydet
    with open('sample_match.json', 'w', encoding='utf-8') as f:
        import json
        json.dump(sample_match, f, indent=2)

    print(f"Örnek maç yapısı 'sample_match.json' dosyasına kaydedildi")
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

# Test işlevi
if __name__ == "__main__":
    fetcher = COH2DataFetcher()

    # Son günün verilerini indir
    yesterday = datetime.now(timezone.utc) - timedelta(days=1)
    matches = fetcher.fetch_matches(yesterday)

    if matches:
        # 1v1 ve 2v2 maçları filtrele
        filtered = fetcher.filter_matches(matches, matchtype_ids=[1, 2])

        print(f"Toplam {len(matches)} maç indirildi")
        print(f"Filtrelenmiş {len(filtered)} maç")

        if filtered:
            # İlk maçın detaylarını göster
            first_match = filtered[0]
            print("\nÖrnek Maç Bilgileri:")
            print(f"Maç ID: {first_match['id']}")
            print(f"Maç tipi: {first_match['matchtype_id']}v{first_match['matchtype_id']}")
            print(f"Harita: {first_match['mapname']}")

            print("\nOyuncular:")
            for player in first_match['matchhistoryreportresults']:
                result = "Kazandı" if player['resulttype'] == 1 else "Kaybetti"
                print(
                    f"ID: {player['profile_id']}, Takım: {player['teamid']}, Irk: {player['race_id']}, Sonuç: {result}")
    else:
        print("Veri indirilemedi")