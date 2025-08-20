package transformer.train;

import datastruct.Matrix;
import net.activation.Softmax;
import net.loss.CategoricalCrossEntropyLoss;
import transformer.Transformer;
import transformer.eval.Eval;
import transformer.modules.Masks;

import java.util.Random;

public class Trainer {

    private final Transformer model;
    private final Softmax softmax = new Softmax();
    private final CategoricalCrossEntropyLoss cce;

    private final int bosId, eosId, padId;

    private Matrix encSelfMask, decSelfMask, crossMask;

    public Trainer(Transformer model, int bosId, int eosId, int padId) {
        this.model = model;
        this.bosId = bosId;
        this.eosId = eosId;
        this.padId = padId;
        cce = new CategoricalCrossEntropyLoss(padId);
    }

    public double trainStep(int[] srcIds, int[] tgtIds) {
        // Teacher-Forcing inputs (Shifted right)
        int[] decIn = TrainUtils.shiftRight(tgtIds, bosId);

        // Pad token masking
        encSelfMask = Masks.makePadMask(srcIds, padId);
        Matrix decPadMask = Masks.makePadMask(tgtIds, padId);

        // Causal Mask
        Matrix causalMask = Masks.makeCausalMask(decIn.length);
        decSelfMask = causalMask.addMat(decPadMask);

        // Cross-Attention Mask
        crossMask = Masks.makeCrossPadMask(decIn.length, srcIds, padId);

        // Transformer forward -> Logits
        Matrix logits = model.forward(srcIds, decIn, encSelfMask, decSelfMask, crossMask, true);

        // Softmax
        Matrix P = softmax.calcActivationResult(logits);

        // Loss
        Matrix ySparse = TrainUtils.toSparseLables(tgtIds);
        double loss = cce.calcLoss(P, ySparse);

        // dLogits
        Matrix dP = cce.calcDerivative(P, ySparse);
        Matrix dLogits = softmax.calcDerivationResult(P, dP);

        // Back & update
        model.backward(dLogits);
        model.update();

        return loss;
    }

    public void train(int[][] srcs, int[][] tgts, int epochs, boolean shuffle) {
        assert (srcs.length == tgts.length);

        int N = srcs.length;
        int[] order = new int[N];

        for(int i=0;i<N;i++) order[i] = i;
        Random rnd = new Random();

        for(int epoch=1;epoch<epochs;epoch++) {
            if(shuffle) {
                for(int i=N-1;i>0;i--) {
                    int j = rnd.nextInt(i+1);
                    int tmp = order[i]; order[i] = order[j]; order[j] = tmp;
                }
            }

            double sumLoss = 0.0;

            int steps = 0;

            for(int k=0;k<N;k++) {
                int idx = order[k];
                int[] src = srcs[idx];
                int[] tgt = tgts[idx];

                double loss = trainStep(src, tgt);

                sumLoss += loss;
                steps++;


            }

            double avgLoss = sumLoss / Math.max(1, steps);

            // Accuracy
            if(epoch % 10 == 0) {
                double sumSeqAcc = 0.0;
                int evalCount = 0;

                for(int k=0;k<N;k++) {
                    int idx = order[k];
                    int[] src = srcs[idx];
                    int[] tgt = tgts[idx];

                    int[] gen = Eval.greedyDecode(model, src, bosId, eosId, padId, 30);
                    double seqAcc = Eval.sequenceMatchRate(tgt, gen, padId, eosId);
                    sumSeqAcc += seqAcc;
                    evalCount++;

                    System.out.print("target : ");;
                    for(int t : tgt) System.out.print(t + ", ");
                    System.out.println();
                    System.out.println("----------------------------------------------------");

                    System.out.print("generated : ");
                    for(int g : gen) System.out.print(g + ", ");
                    System.out.println();
                }
                double avgAcc = sumSeqAcc / Math.max(1, evalCount);

                System.out.printf("Epoch : %d | loss = %.4f | Greddy Seq-Accuracy = %f\n", epoch, avgLoss, avgAcc);
            } else {
                System.out.printf("Epoch : %d | loss = %.4f\n", epoch, avgLoss);
            }
        }
    }
}
