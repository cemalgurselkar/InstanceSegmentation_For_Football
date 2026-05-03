import numpy as np
import supervision as sv
from sports.common.view import ViewTransformer
from sports.configs.soccer import SoccerPitchConfiguration

CONFIG = SoccerPitchConfiguration()


class DistanceTracker:
    """
    Her oyuncunun frame'ler arası hareket mesafesini biriktirir.
    Pitch localization kullanarak piksel → gerçek metre dönüşümü yapar.
    """

    def __init__(self):
        # tracker_id → toplam metre
        self.distances: dict[int, float] = {}
        # tracker_id → son frame'deki pitch koordinatı
        self.last_positions: dict[int, np.ndarray] = {}
        # tracker_id → takım id
        self.team_ids: dict[int, int] = {}

    def update(
        self,
        players: sv.Detections,
        players_team_id: np.ndarray,
        keypoints: sv.KeyPoints,
    ) -> None:
        """
        Her frame'de çağır.

        Args:
            players: Oyuncu detections (tracker_id dolu olmalı).
            players_team_id: Her oyuncunun takım ID'si.
            keypoints: Pitch keypoints (ViewTransformer için).
        """
        if len(players) == 0 or players.tracker_id is None:
            return

        # Yeterli keypoint var mı?
        kp_mask = (keypoints.xy[0][:, 0] > 1) & (keypoints.xy[0][:, 1] > 1)
        if kp_mask.sum() < 4:
            return

        try:
            transformer = ViewTransformer(
                source=keypoints.xy[0][kp_mask].astype(np.float32),
                target=np.array(CONFIG.vertices)[kp_mask].astype(np.float32),
            )
        except Exception:
            return

        # Oyuncu frame koordinatları → pitch koordinatları (metre cinsinden)
        frame_xy = players.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
        try:
            pitch_xy = transformer.transform_points(frame_xy)
        except Exception:
            return

        for i, tracker_id in enumerate(players.tracker_id):
            tracker_id = int(tracker_id)
            current_pos = pitch_xy[i]

            # Takım ID kaydet
            if i < len(players_team_id):
                self.team_ids[tracker_id] = int(players_team_id[i])

            # Mesafe hesapla
            if tracker_id in self.last_positions:
                prev_pos = self.last_positions[tracker_id]
                dist = float(np.linalg.norm(current_pos - prev_pos))

                # Gerçekçi filtre: oyuncu bir frame'de max 5 metre koşabilir
                # (25 FPS videoda ~125 km/h — bu değerin üzeri gürültüdür)
                if dist < 5.0:
                    self.distances[tracker_id] = self.distances.get(tracker_id, 0.0) + dist

            self.last_positions[tracker_id] = current_pos

    def get_distances(self) -> dict[int, float]:
        """tracker_id → metre sözlüğü döner."""
        return dict(self.distances)

    def get_team_distances(self) -> dict[int, dict[int, float]]:
        """
        Takım bazında mesafe sözlüğü döner.
        {team_id: {tracker_id: metre}}
        """
        result: dict[int, dict[int, float]] = {0: {}, 1: {}}
        for tracker_id, dist in self.distances.items():
            team_id = self.team_ids.get(tracker_id, -1)
            if team_id in result:
                result[team_id][tracker_id] = dist
        return result

    def print_summary(self) -> None:
        """Video bitince terminale özet yazdır."""
        team_dists = self.get_team_distances()

        print("\n" + "=" * 45)
        print("📏 KOŞU MESAFESİ ÖZETİ")
        print("=" * 45)

        for team_id in [0, 1]:
            team_name = "Team A" if team_id == 0 else "Team B"
            players = team_dists[team_id]

            if not players:
                continue

            print(f"\n{team_name}:")
            # Mesafeye göre sırala
            sorted_players = sorted(players.items(), key=lambda x: x[1], reverse=True)
            team_total = 0.0
            for tracker_id, dist_m in sorted_players:
                dist_km = dist_m / 1000
                print(f"  Oyuncu {tracker_id:>3}: {dist_km:.2f} km")
                team_total += dist_m

            print(f"  {'Toplam':>10}: {team_total/1000:.2f} km")

        print("=" * 45)

    def save_summary(self, output_path: str) -> None:
        """
        Özeti txt dosyası olarak kaydeder.

        Args:
            output_path: Çıktı dosyası yolu (örn. 'distances.txt').
        """
        team_dists = self.get_team_distances()
        lines = []
        lines.append("KOŞU MESAFESİ ÖZETİ")
        lines.append("=" * 40)

        for team_id in [0, 1]:
            team_name = "Team A" if team_id == 0 else "Team B"
            players = team_dists[team_id]
            if not players:
                continue

            lines.append(f"\n{team_name}:")
            sorted_players = sorted(players.items(), key=lambda x: x[1], reverse=True)
            team_total = 0.0
            for tracker_id, dist_m in sorted_players:
                lines.append(f"  Oyuncu {tracker_id:>3}: {dist_m/1000:.2f} km")
                team_total += dist_m
            lines.append(f"  Toplam     : {team_total/1000:.2f} km")

        lines.append("\n" + "=" * 40)

        with open(output_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines))

        print(f"✅ Mesafe özeti kaydedildi → {output_path}")