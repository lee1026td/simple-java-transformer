import datastruct.Matrix;
import net.Layer;
import net.Network;
import net.activation.Identity;
import net.activation.Softmax;
import net.initializer.Initializer;
import net.normalizer.Normalizer;
import net.normalizer.RMSNorm;
import net.optimizer.AdamOptimizer;
import net.optimizer.Optimizer;
import transformer.Transformer;
import transformer.eval.Eval;
import transformer.modules.Decoder;
import transformer.modules.Encoder;
import transformer.modules.embeddings.PositionalEncoding;
import transformer.modules.embeddings.TokenEmbeddings;
import transformer.train.TrainUtils;
import transformer.train.Trainer;

import java.util.Random;
import java.util.function.Supplier;

public class Main {

    public static void main(String[] args) {
        int BOS = 1, EOS = 2, PAD = 0;

        int N = 2;
        int dModel = 128;
        int maxLength = 30;
        int vocabSize = 5000;
        int dFF = dModel * 4;
        int h = 4;
        double attnDropoutRate = 0.1;
        double dropoutRate = 0.1;
        Optimizer optimizer = new AdamOptimizer(1e-3, 0.9, 0.98, 1e-8);
        Supplier<Normalizer> rmsNorm = () -> new RMSNorm(dModel, 1e-6, optimizer);

        Network lastProjection = new Network(new Layer(dModel, vocabSize, new Identity(), Initializer.InitType.HE));
        lastProjection.setOptimizer(optimizer);


        Transformer model = new Transformer(
                new Encoder(dModel, dFF, h, attnDropoutRate, dropoutRate, optimizer, true, N, rmsNorm),
                new Decoder(dModel, dFF, h, attnDropoutRate, dropoutRate, optimizer, true, N, rmsNorm),
                new TokenEmbeddings(dModel, vocabSize, PAD, optimizer),
                new TokenEmbeddings(dModel, vocabSize, PAD, optimizer),
                new PositionalEncoding(dModel, maxLength, dropoutRate),
                new PositionalEncoding(dModel, maxLength, dropoutRate),
                lastProjection
        );

        Trainer trainer = new Trainer(model, BOS, EOS, PAD);

        int numSamples = 1;
        int minBodyLen = 5;
        int maxBodyLen = 20;

        int[][] srcs = new int[numSamples][];
        int[][] tgts = new int[numSamples][];



        buildCopyDataset(srcs, tgts, numSamples, minBodyLen, maxBodyLen, maxLength, vocabSize, PAD, EOS, 42L);

        trainer.train(srcs, tgts, 100, false);

        /*
        for(int i=0;i<numSamples;i++) {
            for(int j=0;j<srcs[i].length;j++) {
                System.out.print(srcs[i][j] + ", ");
            }
            System.out.println();
            int[] generated = Eval.greedyDecode(model, srcs[i], BOS, EOS, PAD, maxLength);

            for (int k : generated) {
                System.out.print(k + ", ");
            }
            System.out.println();
        }

         */

    }

    // 0,1,2는 PAD,BOS,EOS로 예약. 본문 토큰은 [3 .. vocabSize-1]에서 뽑자.
    static int nonSpecial(Random r, int vocabSize) {
        return 3 + r.nextInt(Math.max(1, vocabSize - 3));
    }

    // 길이 L(본문 길이)짜리 랜덤 시퀀스 생성 (특수토큰 제외)
    static int[] randBody(int L, int vocabSize, Random r) {
        int[] a = new int[L];
        for (int i = 0; i < L; i++) a[i] = nonSpecial(r, vocabSize);
        return a;
    }

    // [본문]을 maxLen까지 PAD로 채움 (src용: EOS 안 붙임)
    static int[] padSrc(int[] body, int maxLen, int PAD) {
        int[] out = new int[maxLen];
        int L = Math.min(body.length, maxLen);
        System.arraycopy(body, 0, out, 0, L);
        for (int i = L; i < maxLen; i++) out[i] = PAD;
        return out;
    }

    // tgt = [본문..., EOS] 를 maxLen까지 PAD
    static int[] buildTgt(int[] body, int maxLen, int PAD, int EOS) {
        int L = body.length;
        int T = Math.min(maxLen, L + 1);  // EOS 1칸
        int[] out = new int[maxLen];
        // 본문 복사
        int i = 0;
        for (; i < Math.min(L, T - 1); i++) out[i] = body[i];
        // EOS
        if (i < maxLen) out[i++] = EOS;
        // PAD
        for (; i < maxLen; i++) out[i] = PAD;
        return out;
    }

    /** Copy Task 전체 샘플 생성
     *  src  = [본문..., PAD...]
     *  tgt  = [본문..., EOS, PAD...]
     */
    static void buildCopyDataset(
            int[][] srcs, int[][] tgts,
            int numSamples, int minLen, int maxBodyLen,
            int maxLen /*모델 maxLength*/, int vocabSize,
            int PAD, int EOS, long seed) {

        Random r = new Random(seed);
        for (int n = 0; n < numSamples; n++) {
            int L = minLen + r.nextInt(Math.max(1, maxBodyLen - minLen + 1)); // 본문 길이
            L = Math.min(L, Math.max(1, maxLen - 1)); // EOS 1칸 남기기
            int[] body = randBody(L, vocabSize, r);
            srcs[n] = padSrc(body, maxLen, PAD);
            tgts[n] = buildTgt(body, maxLen, PAD, EOS);
        }
    }

}
